"""Serverseitiges Multi-Channel Audio-In/Output (sounddevice + Linux Pulse/PipeWire/ALSA-Fallback)."""

from __future__ import annotations

import io
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import wave
from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Callable

import numpy as np

try:
    import sounddevice as sd  # type: ignore

    SOUNDDEVICE_AVAILABLE = True
except Exception:
    sd = None
    SOUNDDEVICE_AVAILABLE = False


TARGET_STT_RATE = 16000
BLOCK_DURATION_SEC = 0.04  # ~40 ms pro Block


@dataclass
class AudioDeviceInfo:
    id: str
    name: str
    direction: str  # "input" | "output"
    channels: int
    default_samplerate: int
    backend: str  # "sounddevice" | "pulse" | "alsa"
    backend_ref: str | int
    channel_names: list[str] = field(default_factory=list)
    is_default: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "direction": self.direction,
            "channels": self.channels,
            "default_samplerate": self.default_samplerate,
            "backend": self.backend,
            "channel_names": self.channel_names,
            "is_default": self.is_default,
        }


def resample_float(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resampelt ein 1D-Float32-Signal mittels linearer Interpolation."""
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    dst_len = max(1, int(round(audio.size * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def time_stretch_wsola(audio: np.ndarray, rate: int, speed: float) -> np.ndarray:
    """Ändert das Sprechtempo ohne Tonhöhenänderung (WSOLA in reinem NumPy)."""
    if abs(speed - 1.0) < 0.01 or audio.size < int(rate * 0.1):
        return audio
    speed = float(np.clip(speed, 0.5, 2.0))
    win_len = max(256, int(0.032 * rate))
    if win_len % 2 == 1:
        win_len += 1
    hs = win_len // 2
    ha = max(16, int(round(hs * speed)))
    search = max(8, hs // 2)
    window = np.hanning(win_len).astype(np.float32)

    out_len = int(np.ceil(audio.size / speed)) + win_len
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    n0 = min(win_len, audio.size)
    out[:n0] += audio[:n0] * window[:n0]
    norm[:n0] += window[:n0]

    nom = ha
    pos_out = hs
    step = max(1, search // 16)
    while nom + win_len <= audio.size and pos_out + win_len <= out.size:
        lo = max(0, nom - search)
        hi = min(audio.size - win_len, nom + search)
        best = nom
        if hi > lo:
            ref = out[pos_out:pos_out + hs]
            ref_norm = float(np.linalg.norm(ref)) + 1e-8
            best_score = -1.0
            for cand in range(lo, hi + 1, step):
                seg = audio[cand:cand + hs]
                score = float(np.dot(ref, seg)) / (ref_norm * (float(np.linalg.norm(seg)) + 1e-8))
                if score > best_score:
                    best_score = score
                    best = cand
        out[pos_out:pos_out + win_len] += audio[best:best + win_len] * window
        norm[pos_out:pos_out + win_len] += window
        nom += ha
        pos_out += hs

    valid = norm > 1e-4
    out[valid] /= norm[valid]
    return np.clip(out[:pos_out + hs], -1.0, 1.0)


def decode_wav_mono(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Liest WAV-Bytes und gibt (mono_float32, sample_rate) zurück."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Nicht unterstützte WAV-Samplebreite: {sampwidth} Bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sr


def extract_channel_float32(frames_int16: np.ndarray, channel: int) -> np.ndarray:
    """Extrahiert einen 1-basierten Kanal (oder 0 = Mix) als Mono-Float32 [-1, 1]."""
    if frames_int16.ndim == 1:
        return frames_int16.astype(np.float32) / 32768.0
    total_ch = frames_int16.shape[1]
    if channel <= 0 or total_ch == 1:
        if total_ch == 1:
            return frames_int16[:, 0].astype(np.float32) / 32768.0
        return frames_int16.astype(np.float32).mean(axis=1) / 32768.0
    ch_idx = min(channel - 1, total_ch - 1)
    return frames_int16[:, ch_idx].astype(np.float32) / 32768.0


def build_multichannel_int16(mono_float: np.ndarray, total_channels: int, channel: int) -> np.ndarray:
    """Erzeugt einen (frames, total_channels) int16-Puffer, der nur den gewählten Kanal bespielt."""
    mono_i16 = np.clip(mono_float * 32767.0, -32768, 32767).astype(np.int16)
    total_channels = max(1, int(total_channels))
    if total_channels == 1:
        return mono_i16.reshape(-1, 1)
    out = np.zeros((mono_i16.size, total_channels), dtype=np.int16)
    if channel <= 0:
        out[:, :] = mono_i16[:, None]
    else:
        ch_idx = min(channel - 1, total_channels - 1)
        out[:, ch_idx] = mono_i16
    return out


# ---------------------------------------------------------------------------
# Geräte-Erkennung
# ---------------------------------------------------------------------------

_ACTIVE_STREAMS_LOCK = threading.Lock()
_ACTIVE_SD_STREAMS = 0


def _pulse_available() -> bool:
    return bool(shutil.which("pactl") and shutil.which("parec") and shutil.which("paplay"))


def _alsa_available() -> bool:
    return bool(os.path.exists("/proc/asound/pcm") and shutil.which("arecord") and shutil.which("aplay"))


def _list_sounddevice_devices(refresh: bool = False) -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    assert sd is not None
    if refresh:
        with _ACTIVE_STREAMS_LOCK:
            can_reinit = _ACTIVE_SD_STREAMS == 0
        if can_reinit:
            try:
                sd._terminate()
                sd._initialize()
            except Exception:
                pass

    hostapis = sd.query_hostapis()
    devices = sd.query_devices()
    try:
        default_in, default_out = sd.default.device
    except Exception:
        default_in, default_out = -1, -1

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []

    for idx, dev in enumerate(devices):
        host_name = ""
        host_idx = dev.get("hostapi")
        if isinstance(host_idx, int) and 0 <= host_idx < len(hostapis):
            host_name = hostapis[host_idx].get("name", "")
        sr = int(round(dev.get("default_samplerate") or 48000))
        label_prefix = f"[{host_name}] " if host_name else ""

        in_ch = int(dev.get("max_input_channels") or 0)
        if in_ch > 0:
            inputs.append(
                AudioDeviceInfo(
                    id=f"sd:{idx}",
                    name=f"{label_prefix}{dev['name']}",
                    direction="input",
                    channels=in_ch,
                    default_samplerate=sr,
                    backend="sounddevice",
                    backend_ref=idx,
                    channel_names=[f"Kanal {c + 1}" for c in range(in_ch)],
                    is_default=(idx == default_in),
                )
            )

        out_ch = int(dev.get("max_output_channels") or 0)
        if out_ch > 0:
            outputs.append(
                AudioDeviceInfo(
                    id=f"sd:{idx}",
                    name=f"{label_prefix}{dev['name']}",
                    direction="output",
                    channels=out_ch,
                    default_samplerate=sr,
                    backend="sounddevice",
                    backend_ref=idx,
                    channel_names=[f"Kanal {c + 1}" for c in range(out_ch)],
                    is_default=(idx == default_out),
                )
            )

    return inputs, outputs


def _parse_pulse_spec(spec: str, channel_map: str) -> tuple[int, int]:
    ch_match = re.search(r"(\d+)ch", spec or "")
    sr_match = re.search(r"(\d+)Hz", spec or "")
    ch_list = [c.strip() for c in (channel_map or "").split(",") if c.strip()]
    channels = int(ch_match.group(1)) if ch_match else max(1, len(ch_list))
    samplerate = int(sr_match.group(1)) if sr_match else 48000
    return max(1, channels), max(8000, samplerate)


def _list_pulse_devices() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    default_source = ""
    default_sink = ""
    try:
        default_source = subprocess.check_output(
            ["pactl", "get-default-source"], text=True, stderr=subprocess.DEVNULL, timeout=3
        ).strip()
    except Exception:
        pass
    try:
        default_sink = subprocess.check_output(
            ["pactl", "get-default-sink"], text=True, stderr=subprocess.DEVNULL, timeout=3
        ).strip()
    except Exception:
        pass

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []

    raw_sources = subprocess.check_output(
        ["pactl", "--format=json", "list", "sources"], text=True, stderr=subprocess.DEVNULL, timeout=5
    )
    for item in json.loads(raw_sources):
        name = item.get("name", "")
        desc = item.get("description") or name
        channels, sr = _parse_pulse_spec(item.get("sample_specification", ""), item.get("channel_map", ""))
        ch_map = [c.strip() for c in (item.get("channel_map") or "").split(",") if c.strip()]
        ch_names = [
            f"Kanal {i + 1} ({ch_map[i]})" if i < len(ch_map) else f"Kanal {i + 1}"
            for i in range(channels)
        ]
        is_monitor = bool(item.get("monitor_source")) or name.endswith(".monitor")
        display = f"{desc} [Monitor]" if is_monitor and "[Monitor]" not in desc else desc
        inputs.append(
            AudioDeviceInfo(
                id=f"pulse:{name}",
                name=display,
                direction="input",
                channels=channels,
                default_samplerate=sr,
                backend="pulse",
                backend_ref=name,
                channel_names=ch_names,
                is_default=(name == default_source),
            )
        )

    # Echte Mikrofone/Inputs vor Monitor-Quellen sortieren
    inputs.sort(key=lambda d: (not d.is_default, "[Monitor]" in d.name, d.name.lower()))

    raw_sinks = subprocess.check_output(
        ["pactl", "--format=json", "list", "sinks"], text=True, stderr=subprocess.DEVNULL, timeout=5
    )
    for item in json.loads(raw_sinks):
        name = item.get("name", "")
        desc = item.get("description") or name
        channels, sr = _parse_pulse_spec(item.get("sample_specification", ""), item.get("channel_map", ""))
        ch_map = [c.strip() for c in (item.get("channel_map") or "").split(",") if c.strip()]
        ch_names = [
            f"Kanal {i + 1} ({ch_map[i]})" if i < len(ch_map) else f"Kanal {i + 1}"
            for i in range(channels)
        ]
        outputs.append(
            AudioDeviceInfo(
                id=f"pulse:{name}",
                name=desc,
                direction="output",
                channels=channels,
                default_samplerate=sr,
                backend="pulse",
                backend_ref=name,
                channel_names=ch_names,
                is_default=(name == default_sink),
            )
        )

    outputs.sort(key=lambda d: (not d.is_default, d.name.lower()))
    return inputs, outputs


def _probe_alsa_channels(alsa_hw: str, direction: str) -> int:
    cmd = ["arecord" if direction == "input" else "aplay", "-D", alsa_hw, "--dump-hw-params"]
    cmd += ["-d", "1", "/dev/null"] if direction == "input" else ["/dev/zero"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
        text = (res.stdout or "") + "\n" + (res.stderr or "")
        m = re.search(r"CHANNELS:\s*(?:\[(\d+)\s+(\d+)\]|(\d+))", text)
        if m:
            return max(1, int(m.group(2) or m.group(3)))
    except Exception:
        pass
    return 2


def _list_alsa_devices() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    cards: dict[int, str] = {}
    if os.path.exists("/proc/asound/cards"):
        with open("/proc/asound/cards", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.match(r"^\s*(\d+)\s+\[[^\]]+\]:\s*.*?-\s*(.+)$", line)
                if m:
                    cards[int(m.group(1))] = m.group(2).strip()

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []
    with open("/proc/asound/pcm", "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"^(\d+)-(\d+):\s*([^:]+):(.*)$", line.strip())
            if not m:
                continue
            card_num = int(m.group(1))
            dev_num = int(m.group(2))
            pcm_name = m.group(3).strip()
            caps = m.group(4)
            card_label = cards.get(card_num, f"Card {card_num}")
            hw_ref = f"hw:{card_num},{dev_num}"
            plughw_ref = f"plughw:{card_num},{dev_num}"
            label = f"{card_label} – {pcm_name} ({hw_ref})"

            if "capture" in caps:
                ch = _probe_alsa_channels(hw_ref, "input")
                inputs.append(
                    AudioDeviceInfo(
                        id=f"alsa:{plughw_ref}",
                        name=label,
                        direction="input",
                        channels=ch,
                        default_samplerate=48000,
                        backend="alsa",
                        backend_ref=plughw_ref,
                        channel_names=[f"Kanal {c + 1}" for c in range(ch)],
                        is_default=(len(inputs) == 0),
                    )
                )
            if "playback" in caps:
                ch = _probe_alsa_channels(hw_ref, "output")
                outputs.append(
                    AudioDeviceInfo(
                        id=f"alsa:{plughw_ref}",
                        name=label,
                        direction="output",
                        channels=ch,
                        default_samplerate=48000,
                        backend="alsa",
                        backend_ref=plughw_ref,
                        channel_names=[f"Kanal {c + 1}" for c in range(ch)],
                        is_default=(len(outputs) == 0),
                    )
                )
    return inputs, outputs


def list_audio_devices(refresh: bool = False) -> dict:
    """Erkennt alle serverseitigen Audio-In- und Output-Geräte inkl. Kanalanzahl."""
    errors: list[str] = []

    if SOUNDDEVICE_AVAILABLE:
        try:
            inputs, outputs = _list_sounddevice_devices(refresh=refresh)
            return {
                "backend": "sounddevice",
                "sounddevice_installed": True,
                "inputs": [d.to_dict() for d in inputs],
                "outputs": [d.to_dict() for d in outputs],
                "error": None,
            }
        except Exception as exc:
            errors.append(f"sounddevice: {exc}")

    if _pulse_available():
        try:
            inputs, outputs = _list_pulse_devices()
            return {
                "backend": "pulse",
                "sounddevice_installed": SOUNDDEVICE_AVAILABLE,
                "inputs": [d.to_dict() for d in inputs],
                "outputs": [d.to_dict() for d in outputs],
                "error": None,
            }
        except Exception as exc:
            errors.append(f"pulse: {exc}")

    if _alsa_available():
        try:
            inputs, outputs = _list_alsa_devices()
            return {
                "backend": "alsa",
                "sounddevice_installed": SOUNDDEVICE_AVAILABLE,
                "inputs": [d.to_dict() for d in inputs],
                "outputs": [d.to_dict() for d in outputs],
                "error": None,
            }
        except Exception as exc:
            errors.append(f"alsa: {exc}")

    return {
        "backend": "none",
        "sounddevice_installed": SOUNDDEVICE_AVAILABLE,
        "inputs": [],
        "outputs": [],
        "error": "; ".join(errors) if errors else "Kein Audio-Backend verfügbar (sounddevice / PulseAudio / ALSA).",
    }


def _find_device(device_id: str | None, direction: str) -> AudioDeviceInfo:
    if SOUNDDEVICE_AVAILABLE:
        try:
            ins, outs = _list_sounddevice_devices(refresh=False)
            pool = ins if direction == "input" else outs
            if device_id:
                for d in pool:
                    if d.id == device_id:
                        return d
            if not device_id or (device_id and not device_id.startswith(("pulse:", "alsa:"))):
                for d in pool:
                    if d.is_default:
                        return d
                if pool:
                    return pool[0]
        except Exception:
            pass

    if _pulse_available() and (not device_id or device_id.startswith("pulse:")):
        try:
            ins, outs = _list_pulse_devices()
            pool = ins if direction == "input" else outs
            if device_id:
                for d in pool:
                    if d.id == device_id:
                        return d
            for d in pool:
                if d.is_default:
                    return d
            if pool:
                return pool[0]
        except Exception:
            pass

    if _alsa_available() and (not device_id or device_id.startswith("alsa:")):
        ins, outs = _list_alsa_devices()
        pool = ins if direction == "input" else outs
        if device_id:
            for d in pool:
                if d.id == device_id:
                    return d
        if pool:
            return pool[0]

    raise RuntimeError(f"Kein passendes Server-Audio-{'Input' if direction == 'input' else 'Output'}-Gerät gefunden.")


# ---------------------------------------------------------------------------
# Serverseitiger Audio-Output (Queue + Multi-Channel-Wiedergabe)
# ---------------------------------------------------------------------------

class ServerAudioPlayer:
    """Spielt TTS-WAV-Audio nacheinander über das gewählte Server-Gerät und -Kanal ab."""

    SENTENCE_PAUSE_SEC = 0.25

    def __init__(self) -> None:
        self._queues: dict[str, queue.Queue[tuple[int, bytes, str | None, int, float, Callable[[], None] | None]]] = {
            "ru": queue.Queue(), "en": queue.Queue(),
        }
        self._playing = False
        self._active_playbacks = 0
        self._lock = threading.Lock()
        self._playback_lock = threading.Lock()
        self._generation = 0
        self._abort_event = threading.Event()
        self._current_proc: subprocess.Popen[bytes] | None = None
        self._on_state_change: Callable[[bool], None] | None = None
        self._workers = [
            threading.Thread(target=self._run, args=(lang,), daemon=True, name=f"server-audio-out-{lang}")
            for lang in self._queues
        ]
        for worker in self._workers:
            worker.start()

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    def set_state_callback(self, cb: Callable[[bool], None] | None) -> None:
        self._on_state_change = cb

    def _set_playing(self, val: bool) -> None:
        changed = False
        with self._lock:
            if self._playing != val:
                self._playing = val
                changed = True
        if changed and self._on_state_change:
            try:
                self._on_state_change(val)
            except Exception:
                pass

    def _change_active_playbacks(self, change: int) -> None:
        with self._lock:
            self._active_playbacks = max(0, self._active_playbacks + change)
            playing = self._active_playbacks > 0
        self._set_playing(playing)

    def enqueue(
        self,
        wav_bytes: bytes,
        device_id: str | None = None,
        channel: int = 0,
        speed: float = 1.0,
        target_lang: str = "ru",
        *,
        on_started: Callable[[], None] | None = None,
    ) -> None:
        if target_lang not in self._queues:
            raise ValueError(f"Nicht unterstützte TTS-Zielsprache: {target_lang}")
        with self._lock:
            gen = self._generation
        self._queues[target_lang].put((gen, wav_bytes, device_id, int(channel), float(speed), on_started))

    def stop_all(self) -> None:
        """Bricht die laufende Server-Wiedergabe sofort ab und leert die Warteschlange."""
        with self._lock:
            self._generation += 1
            self._abort_event.set()
            proc = self._current_proc
            for audio_queue in self._queues.values():
                while not audio_queue.empty():
                    try:
                        audio_queue.get_nowait()
                        audio_queue.task_done()
                    except queue.Empty:
                        break
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        if SOUNDDEVICE_AVAILABLE and sd is not None:
            try:
                sd.stop()
            except Exception:
                pass
        self._set_playing(False)

    def _play_blocking(self, gen: int, wav_bytes: bytes, device_id: str | None, channel: int, speed: float,
                       on_started: Callable[[], None] | None) -> None:
        with self._lock:
            if gen != self._generation:
                return
            self._abort_event.clear()

        dev = _find_device(device_id, "output")
        mono, wav_sr = decode_wav_mono(wav_bytes)
        if mono.size == 0 or self._abort_event.is_set():
            return

        if abs(speed - 1.0) >= 0.01:
            mono = time_stretch_wsola(mono, wav_sr, speed)

        if self._abort_event.is_set():
            return

        if dev.backend == "sounddevice":
            self._play_sounddevice(dev, mono, wav_sr, channel, on_started)
        elif dev.backend == "pulse":
            self._play_pulse(gen, dev, mono, wav_sr, channel, on_started)
        elif dev.backend == "alsa":
            self._play_alsa(gen, dev, mono, wav_sr, channel, on_started)
        else:
            raise RuntimeError(f"Unbekanntes Audio-Backend: {dev.backend}")

    def _play_sounddevice(self, dev: AudioDeviceInfo, mono: np.ndarray, wav_sr: int, channel: int,
                          on_started: Callable[[], None] | None) -> None:
        global _ACTIVE_SD_STREAMS
        assert sd is not None
        candidates = []
        for sr in (dev.default_samplerate, 48000, 44100, wav_sr):
            if sr and sr not in candidates:
                candidates.append(int(sr))

        last_exc: Exception | None = None
        for sr in candidates:
            resampled = resample_float(mono, wav_sr, sr)
            frames = build_multichannel_int16(resampled, dev.channels, channel)
            try:
                with _ACTIVE_STREAMS_LOCK:
                    _ACTIVE_SD_STREAMS += 1
                try:
                    sd.play(frames, samplerate=sr, device=dev.backend_ref, blocking=False)
                    if on_started is not None:
                        on_started()
                        on_started = None
                    stream = sd.get_stream()
                    while stream is not None and stream.active:
                        if self._abort_event.wait(0.02):
                            sd.stop()
                            break
                finally:
                    with _ACTIVE_STREAMS_LOCK:
                        _ACTIVE_SD_STREAMS = max(0, _ACTIVE_SD_STREAMS - 1)
                return
            except Exception as exc:
                last_exc = exc
        if last_exc:
            raise last_exc

    def _play_subproc(self, gen: int, cmd: list[str], raw_bytes: bytes,
                      on_started: Callable[[], None] | None) -> None:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        with self._lock:
            if gen != self._generation or self._abort_event.is_set():
                proc.terminate()
                return
            self._current_proc = proc

        try:
            assert proc.stdin is not None
            chunk_size = 16384
            for i in range(0, len(raw_bytes), chunk_size):
                if self._abort_event.is_set():
                    break
                try:
                    proc.stdin.write(raw_bytes[i:i + chunk_size])
                    proc.stdin.flush()
                    if on_started is not None:
                        on_started()
                        on_started = None
                except BrokenPipeError:
                    break
            try:
                proc.stdin.close()
            except Exception:
                pass

            while proc.poll() is None:
                if self._abort_event.wait(0.03):
                    proc.terminate()
                    break
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        finally:
            with self._lock:
                if self._current_proc is proc:
                    self._current_proc = None

    def _play_pulse(self, gen: int, dev: AudioDeviceInfo, mono: np.ndarray, wav_sr: int, channel: int,
                   on_started: Callable[[], None] | None) -> None:
        sr = dev.default_samplerate or 48000
        resampled = resample_float(mono, wav_sr, sr)
        frames = build_multichannel_int16(resampled, dev.channels, channel)
        cmd = [
            "paplay",
            "-d",
            str(dev.backend_ref),
            "--raw",
            f"--rate={sr}",
            f"--channels={dev.channels}",
            "--format=s16le",
        ]
        self._play_subproc(gen, cmd, frames.tobytes(), on_started)

    def _play_alsa(self, gen: int, dev: AudioDeviceInfo, mono: np.ndarray, wav_sr: int, channel: int,
                   on_started: Callable[[], None] | None) -> None:
        sr = dev.default_samplerate or 48000
        resampled = resample_float(mono, wav_sr, sr)
        frames = build_multichannel_int16(resampled, dev.channels, channel)
        cmd = [
            "aplay",
            "-q",
            "-D",
            str(dev.backend_ref),
            "-f",
            "S16_LE",
            "-r",
            str(sr),
            "-c",
            str(dev.channels),
            "-t",
            "raw",
        ]
        self._play_subproc(gen, cmd, frames.tobytes(), on_started)

    def _run(self, lang: str) -> None:
        audio_queue = self._queues[lang]
        while True:
            gen, wav_bytes, device_id, channel, speed, on_started = audio_queue.get()
            with self._lock:
                stale = gen != self._generation
            if stale:
                audio_queue.task_done()
                continue

            self._change_active_playbacks(1)
            try:
                # Jede Sprache besitzt eine Queue; die Sperre verhindert auch RU/EN-Überlagerungen.
                with self._playback_lock:
                    self._play_blocking(gen, wav_bytes, device_id, channel, speed, on_started)
            except Exception as exc:
                print(f"[ServerAudioOut] Wiedergabefehler ({lang}): {exc}")
            finally:
                audio_queue.task_done()
                self._change_active_playbacks(-1)
                if not audio_queue.empty() and not self._abort_event.is_set():
                    self._abort_event.wait(self.SENTENCE_PAUSE_SEC)


server_player = ServerAudioPlayer()


# ---------------------------------------------------------------------------
# Serverseitiger Audio-Input (Multi-Channel-Capture -> 16 kHz Mono Float32)
# ---------------------------------------------------------------------------

class ServerAudioCapture:
    """Liest kontinuierlich Audio-Blöcke eines gewählten Kanals als 16-kHz-Mono."""

    def __init__(
        self,
        device_id: str | None,
        channel: int,
        on_block: Callable[[np.ndarray], None] | None,
        on_error: Callable[[str], None] | None = None,
        *,
        on_timed_block: Callable[[np.ndarray, int], None] | None = None,
    ) -> None:
        if (on_block is None) == (on_timed_block is None):
            raise ValueError("Genau ein Audio-Callback ist erforderlich.")
        self.device = _find_device(device_id, "input")
        self.channel = int(channel)
        self.on_block = on_block
        self.on_timed_block = on_timed_block
        self.on_error = on_error
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="server-audio-in")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _emit_block(self, frames: np.ndarray, src_rate: int, first_sample_ns: int) -> None:
        mono = extract_channel_float32(frames, self.channel)
        mono_16k = resample_float(mono, src_rate, TARGET_STT_RATE)
        if self.on_timed_block is not None:
            self.on_timed_block(mono_16k, max(0, first_sample_ns))
        elif self.on_block is not None:
            self.on_block(mono_16k)

    def _emit_raw_block(self, raw_int16: bytes, src_rate: int, total_channels: int, read_ns: int) -> None:
        frames = np.frombuffer(raw_int16, dtype="<i2")
        frame_count = frames.size // total_channels
        if frame_count:
            # parec/arecord liefern keine ADC-Zeitstempel.
            first_sample_ns = read_ns - frame_count * 1_000_000_000 // src_rate
            self._emit_block(frames[:frame_count * total_channels].reshape(-1, total_channels),
                             src_rate, first_sample_ns)

    def _run(self) -> None:
        try:
            if self.device.backend == "sounddevice":
                self._run_sounddevice()
            elif self.device.backend == "pulse":
                self._run_pulse()
            elif self.device.backend == "alsa":
                self._run_alsa()
            else:
                raise RuntimeError(f"Unbekanntes Audio-Backend: {self.device.backend}")
        except Exception as exc:
            if not self._stop_event.is_set() and self.on_error:
                self.on_error(str(exc))

    def _run_sounddevice(self) -> None:
        global _ACTIVE_SD_STREAMS
        assert sd is not None

        candidates = []
        for sr in (self.device.default_samplerate, 48000, 44100, TARGET_STT_RATE):
            if sr and sr not in candidates:
                candidates.append(int(sr))

        last_exc: Exception | None = None
        for sr in candidates:
            blocksize = max(256, int(round(sr * BLOCK_DURATION_SEC)))
            try:
                with _ACTIVE_STREAMS_LOCK:
                    _ACTIVE_SD_STREAMS += 1
                try:
                    def _cb(indata, frames, time_info, status):
                        if self._stop_event.is_set():
                            return
                        if self.on_timed_block is not None and status.input_overflow:
                            if self.on_error is not None:
                                self.on_error("Mikrofon-Eingabepuffer übergelaufen.")
                            self._stop_event.set()
                            raise sd.CallbackAbort
                        first_sample_ns = 0
                        if self.on_timed_block is not None:
                            # ADC-Zeit in die monotone Zeitbasis der Pipeline übertragen.
                            now_ns = monotonic_ns()
                            adc, current = time_info.inputBufferAdcTime, time_info.currentTime
                            age_ns = (round((current - adc) * 1_000_000_000)
                                      if 0 < adc <= current else frames * 1_000_000_000 // sr)
                            first_sample_ns = now_ns - age_ns
                        self._emit_block(indata, sr, first_sample_ns)

                    with sd.InputStream(
                        device=self.device.backend_ref,
                        channels=self.device.channels,
                        samplerate=sr,
                        dtype="int16",
                        blocksize=blocksize,
                        callback=_cb,
                    ):
                        while not self._stop_event.wait(0.05):
                            pass
                    return
                finally:
                    with _ACTIVE_STREAMS_LOCK:
                        _ACTIVE_SD_STREAMS = max(0, _ACTIVE_SD_STREAMS - 1)
            except Exception as exc:
                last_exc = exc
        if last_exc:
            raise last_exc

    def _run_subproc(self, cmd: list[str], sr: int, total_ch: int) -> None:
        block_frames = max(256, int(round(sr * BLOCK_DURATION_SEC)))
        frame_bytes = total_ch * 2
        chunk_bytes = block_frames * frame_bytes
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=chunk_bytes,
        )
        assert self._proc.stdout is not None
        remainder = b""
        try:
            while not self._stop_event.is_set():
                chunk = self._proc.stdout.read(chunk_bytes)
                read_ns = monotonic_ns()
                if not chunk:
                    break
                buf = remainder + chunk
                usable_bytes = (len(buf) // frame_bytes) * frame_bytes
                remainder = buf[usable_bytes:]
                if usable_bytes > 0:
                    self._emit_raw_block(buf[:usable_bytes], sr, total_ch, read_ns)
        finally:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None

    def _run_pulse(self) -> None:
        sr = self.device.default_samplerate or 48000
        cmd = [
            "parec",
            "-d",
            str(self.device.backend_ref),
            "--raw",
            f"--rate={sr}",
            f"--channels={self.device.channels}",
            "--format=s16le",
            "--latency-msec=40",
        ]
        self._run_subproc(cmd, sr, self.device.channels)

    def _run_alsa(self) -> None:
        sr = self.device.default_samplerate or 48000
        cmd = [
            "arecord",
            "-q",
            "-D",
            str(self.device.backend_ref),
            "-f",
            "S16_LE",
            "-r",
            str(sr),
            "-c",
            str(self.device.channels),
            "-t",
            "raw",
        ]
        self._run_subproc(cmd, sr, self.device.channels)
