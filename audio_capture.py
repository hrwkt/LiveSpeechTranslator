"""Streaming-Audioaufnahme und Silero-VAD für eine Sitzung der modularen Pipeline."""

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4
import wave

import av
import numpy as np

from audio_io import ServerAudioCapture, TARGET_STT_RATE
from chunk_events import ChunkEvent
from languages import TargetLanguage
from pipeline_config import CaptureConfig

FRAME_SAMPLES = 512  # 32 ms Silero v6 bei 16 kHz
SAMPLES_PER_MS = TARGET_STT_RATE // 1000
NS_PER_SAMPLE = 1_000_000_000 // TARGET_STT_RATE
PRE_ROLL_FRAMES = 3
TAIL_SAMPLES = 64 * SAMPLES_PER_MS


class SileroVAD:
    """Teilt die ONNX-Session mit faster-whisper, aber nicht den rekurrenten Zustand."""

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros_like(self._h)
        self._context = np.zeros(64, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        audio = np.concatenate((self._context, frame))[None, :]
        probability, self._h, self._c = self._session.run(
            None, {"input": audio, "h": self._h, "c": self._c},
        )
        self._context = frame[-64:].copy()
        return float(probability.item())


@dataclass(frozen=True)
class CapturedSegment:
    """Ein Segment besitzt eine Audio-Referenz, die genau einmal freigegeben wird."""

    event: ChunkEvent
    pcm16: bytes
    _release_callback: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    _release_lock: Lock = field(default_factory=Lock, repr=False, compare=False)
    _released: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def duration_ms(self) -> float:
        return len(self.pcm16) / (2 * SAMPLES_PER_MS)

    def release(self) -> None:
        """Gibt die TTS-Referenz frei; mehrfache Aufrufe sind harmlos."""
        with self._release_lock:
            if self._released:
                return
            object.__setattr__(self, "_released", True)
        if self._release_callback is not None:
            self._release_callback()


def _sample_time(anchors: list[tuple[int, int]], offset: int) -> int:
    # Ein VAD-Fenster kann über mehrere Capture-Blöcke reichen.
    index, time_ns = next((i, t) for i, t in reversed(anchors) if i <= offset)
    return time_ns + (offset - index) * NS_PER_SAMPLE


class AudioCaptureSession:
    """Segmentiert Mono-Float32 bei 16 kHz; feed/finish/close haben einen Aufrufer.

    configure() darf parallel zur Aufnahme laufen. Die WAV-Dateien gehören zur
    Sitzung und werden beim Verlassen des Context Managers gelöscht.
    """

    def __init__(
        self, *, target_lang: TargetLanguage, session_id: str | None = None,
        config: CaptureConfig | None = None, ring_size: int = 50,
        vad: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        if ring_size < 1:
            raise ValueError("Der Ringpuffer benötigt mindestens einen Platz.")
        self.session_id = uuid4().hex if session_id is None else session_id
        self.target_lang = target_lang
        self._config = config if config is not None else CaptureConfig()
        self._config_lock = Lock()
        self._vad = vad if vad is not None else SileroVAD()
        self._temp = TemporaryDirectory(prefix="live-speech-")
        self.directory = Path(self._temp.name)
        self._ring_size = ring_size
        self._events: deque[ChunkEvent] = deque()
        self._ring_lock = Lock()
        self._leases: set[str] = set()
        self._retired: set[str] = set()
        self._pending = np.empty(0, dtype=np.float32)
        self._anchors: list[tuple[int, int]] = []
        self._pre_roll: deque[tuple[bytes, int]] = deque(maxlen=PRE_ROLL_FRAMES)
        self._pcm = bytearray()
        self._start_ns = self._lead = self._last_voice = 0
        self._min_samples = self._max_samples = 0
        self._was_voiced = self._finished = self._closed = False

    def __enter__(self) -> "AudioCaptureSession":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @property
    def retained_events(self) -> tuple[ChunkEvent, ...]:
        with self._ring_lock:
            return tuple(self._events)

    def _release_audio(self, chunk_id: str) -> None:
        """Löscht nur aus dem Ring verdrängte Dateien und niemals eine aktive TTS-Referenz."""
        with self._ring_lock:
            self._leases.discard(chunk_id)
            should_delete = chunk_id in self._retired and not self._closed
            self._retired.discard(chunk_id)
        if should_delete:
            (self.directory / f"{chunk_id}.wav").unlink(missing_ok=True)

    def configure(self, **changes) -> CaptureConfig:
        """Gain/Stille ab dem nächsten Frame, Längengrenzen ab dem nächsten Segment."""
        with self._config_lock:
            self._config = CaptureConfig.model_validate(self._config.model_dump() | changes)
            return self._config

    def feed(self, mono: np.ndarray, *, t_first_sample_ns: int) -> list[CapturedSegment]:
        """t_first_sample_ns bezeichnet den Beginn dieses Blocks, nicht seine Verarbeitung."""
        if self._finished or self._closed:
            raise RuntimeError("Die Aufnahme ist beendet.")
        if mono.ndim != 1 or t_first_sample_ns < 0:
            raise ValueError("Erwartet werden Mono-Samples und ein nichtnegativer Zeitstempel.")
        if not mono.size:
            return []
        anchors = [*self._anchors, (self._pending.size, t_first_sample_ns)]
        samples = np.concatenate((self._pending, mono.astype(np.float32, copy=False)))
        consumed = samples.size // FRAME_SAMPLES * FRAME_SAMPLES
        segments = []
        for offset in range(0, consumed, FRAME_SAMPLES):
            segments.extend(self._frame(samples[offset:offset + FRAME_SAMPLES], offset, anchors))
        self._pending = samples[consumed:].copy()
        self._anchors = []
        if self._pending.size:
            self._anchors.append((0, _sample_time(anchors, consumed)))
            self._anchors.extend((i - consumed, t) for i, t in anchors if i > consumed)
        return segments

    def finish(self) -> list[CapturedSegment]:
        """Verarbeitet den letzten Teilframe; nur die echten Samples werden gespeichert."""
        if self._finished or self._closed:
            return []
        self._finished = True
        segments = self._frame(self._pending, 0, self._anchors) if self._pending.size else []
        self._pending = np.empty(0, dtype=np.float32)
        self._anchors.clear()
        if self._pcm:
            segment = self._emit()
            if segment is not None:
                segments.append(segment)
        self._pre_roll.clear()
        return segments

    def close(self) -> None:
        self._closed = True
        self._pending = np.empty(0, dtype=np.float32)
        self._anchors.clear()
        self._pre_roll.clear()
        self._pcm.clear()
        self._temp.cleanup()
        with self._ring_lock:
            self._events.clear()
            self._leases.clear()
            self._retired.clear()

    def _frame(self, frame: np.ndarray, offset: int, anchors: list[tuple[int, int]]) -> list[CapturedSegment]:
        with self._config_lock:
            config = self._config
        gained = np.clip(frame * config.mic_gain, -1.0, 1.0)
        vad_frame = np.pad(gained, (0, FRAME_SAMPLES - gained.size)) if gained.size < FRAME_SAMPLES else gained
        # Hysterese gegen Flattern an der Sprachschwelle, auch am Zwangsschnitt.
        voiced = self._vad(vad_frame) >= (0.35 if self._pcm or self._was_voiced else 0.5)
        self._was_voiced = voiced
        pcm = np.clip(gained * 32768, -32768, 32767).astype("<i2").tobytes()
        segments = []
        pos = 0
        while pos < frame.size:
            if not self._pcm:
                start_ns = _sample_time(anchors, offset + pos)
                if not voiced:
                    self._pre_roll.append((pcm[pos * 2:], start_ns))
                    break
                self._start_segment(start_ns, config)

            take = min(frame.size - pos, self._max_samples - len(self._pcm) // 2)
            self._pcm.extend(pcm[pos * 2:(pos + take) * 2])
            pos += take
            size = len(self._pcm) // 2
            if voiced:
                self._last_voice = size
            if size == self._max_samples or size - self._last_voice >= config.vad_silence_ms * SAMPLES_PER_MS:
                segment = self._emit()
                if segment is not None:
                    segments.append(segment)
        return segments

    def _start_segment(self, start_ns: int, config: CaptureConfig) -> None:
        self._min_samples = config.min_segment_ms * SAMPLES_PER_MS
        self._max_samples = config.max_segment_ms * SAMPLES_PER_MS
        spare = self._max_samples - self._min_samples
        self._start_ns = start_ns
        for pre_pcm, time_ns in reversed(self._pre_roll):
            take = min(spare, len(pre_pcm) // 2)
            if not take:
                break
            self._pcm[:0] = pre_pcm[-2 * take:]
            self._start_ns = time_ns + (len(pre_pcm) // 2 - take) * NS_PER_SAMPLE
            spare -= take
        self._pre_roll.clear()
        self._lead = len(self._pcm) // 2

    def _emit(self) -> CapturedSegment | None:
        audio_end = min(len(self._pcm) // 2, self._last_voice + TAIL_SAMPLES)
        valid = self._last_voice - self._lead >= self._min_samples
        pcm = bytes(self._pcm[:audio_end * 2]) if valid else b""
        self._pcm.clear()
        self._last_voice = 0
        if not valid:
            return None

        chunk_id = uuid4().hex
        path = self.directory / f"{chunk_id}.wav"
        event = ChunkEvent(
            chunk_id=chunk_id, session_id=self.session_id, target_lang=self.target_lang,
            t_capture_ms=self._start_ns // 1_000_000, audio_ref_path=str(path),
        )
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, TARGET_STT_RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)

        evicted_id = None
        with self._ring_lock:
            if self._closed:
                path.unlink(missing_ok=True)
                raise RuntimeError("Die Aufnahme ist beendet.")
            if len(self._events) == self._ring_size:
                evicted = self._events.popleft()
                evicted_id = evicted.chunk_id
                if evicted_id in self._leases:
                    self._retired.add(evicted_id)
            self._leases.add(chunk_id)
            self._events.append(event)
        if evicted_id is not None and evicted_id not in self._retired:
            (self.directory / f"{evicted_id}.wav").unlink(missing_ok=True)
        return CapturedSegment(event, pcm, _release_callback=lambda: self._release_audio(chunk_id))


def wav_blocks(path: Path, *, start_ns: int = 0) -> Iterator[tuple[np.ndarray, int]]:
    """Liest WAV blockweise, standardmäßig mit Zeitstempeln relativ zum Dateibeginn."""
    offset = 0
    with av.open(str(path), format="wav") as source:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_STT_RATE)
        for frame in source.decode(audio=0):
            for block in resampler.resample(frame):
                yield block.to_ndarray().reshape(-1), start_ns + offset * NS_PER_SAMPLE
                offset += block.samples
        for block in resampler.resample(None):
            yield block.to_ndarray().reshape(-1), start_ns + offset * NS_PER_SAMPLE
            offset += block.samples


def microphone_blocks(device_id: str | None = None, channel: int = 1) -> Iterator[tuple[np.ndarray, int]]:
    """Entkoppelt VAD und WAV-I/O vom Callback; Abbruch statt unbemerkter Lücken."""
    blocks: Queue[tuple[np.ndarray, int]] = Queue(maxsize=64)
    errors: Queue[str] = Queue(maxsize=1)

    def on_error(message: str) -> None:
        try:
            errors.put_nowait(message)
        except Full:
            pass

    def on_block(samples: np.ndarray, first_sample_ns: int) -> None:
        try:
            blocks.put_nowait((samples, first_sample_ns))
        except Full:
            on_error("Audioverarbeitung kommt mit der Aufnahme nicht nach.")

    capture = ServerAudioCapture(device_id, channel, None, on_error, on_timed_block=on_block)
    capture.start()
    try:
        while True:
            if not errors.empty():
                raise RuntimeError(errors.get_nowait())
            try:
                yield blocks.get(timeout=0.1)
            except Empty:
                if not capture.is_running and errors.empty():
                    raise RuntimeError("Mikrofonstream unerwartet beendet.") from None
    finally:
        capture.stop()
