import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import wave

import numpy as np
from pydantic import ValidationError

from audio_capture import AudioCaptureSession, NS_PER_SAMPLE, SileroVAD, wav_blocks
from audio_io import AudioDeviceInfo, ServerAudioCapture, TARGET_STT_RATE
from pipeline_config import CaptureConfig


def samples(ms, level=0):
    return np.full(int(ms * TARGET_STT_RATE / 1000), level, dtype=np.float32)


def level_vad(frame):
    return float(np.max(np.abs(frame)) > 0.2)


class AudioCaptureTests(unittest.TestCase):
    def session(self, *, ring_size=50, **config):
        session = AudioCaptureSession(
            session_id="test-session", target_lang="en", ring_size=ring_size, vad=level_vad,
            config=CaptureConfig(**({"min_segment_ms": 100, "vad_silence_ms": 350} | config)),
        )
        self.addCleanup(session.close)
        return session

    def test_dummy_wav_ring_eviction_and_cleanup(self):
        # Synthetische Sprachblöcke mit einer kurzen Innenpause und einer langen Trennpause.
        audio = np.concatenate([samples(320), samples(160, .4), samples(96), samples(160, .4),
                                samples(512), samples(160, .4), samples(512)])
        with tempfile.TemporaryDirectory() as directory, self.session(ring_size=1) as session:
            source = Path(directory) / "dummy.wav"
            with wave.open(str(source), "wb") as wav:
                wav.setparams((1, 2, TARGET_STT_RATE, 0, "NONE", "not compressed"))
                wav.writeframes((audio * 32768).astype("<i2").tobytes())
            segments = []
            for block, start_ns in wav_blocks(source):
                segments.extend(session.feed(block, t_first_sample_ns=start_ns))
            segments.extend(session.finish())
            first, last = segments
            first_path, last_path = [Path(seg.event.audio_ref_path) for seg in segments]
            self.assertEqual([seg.event.t_capture_ms for seg in segments], [224, 1152])
            self.assertEqual([seg.duration_ms for seg in segments], [576, 320])
            self.assertNotEqual(first.event.chunk_id, last.event.chunk_id)
            # Die verdrängte Datei bleibt als mögliche TTS-Referenz bis zur Freigabe bestehen.
            self.assertTrue(first_path.exists())
            first.release()
            self.assertFalse(first_path.exists())
            self.assertEqual(list(session.directory.iterdir()), [last_path])
            self.assertEqual(last_path.stem, last.event.chunk_id)
            self.assertEqual(session.retained_events, (last.event,))
            self.assertEqual(last.event.session_id, "test-session")
            with wave.open(str(last_path), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
                self.assertEqual(wav.readframes(wav.getnframes()), last.pcm16)
        self.assertFalse(session.directory.exists())

    def test_cap_splits_inside_a_vad_frame_without_losing_or_duplicating_samples(self):
        with self.session(min_segment_ms=32, max_segment_ms=75) as session:
            input_audio = np.linspace(.3, .8, 16 * 192, dtype=np.float32)
            segs = session.feed(input_audio[:1100], t_first_sample_ns=1_000_000_000)
            # Der Zwangsschnitt bei Sample 1200 liegt im zweiten Capture-Block.
            second_start = 1_071_000_000
            segs += session.feed(input_audio[1100:], t_first_sample_ns=second_start)
            segs += session.finish()
            self.assertEqual([seg.duration_ms for seg in segs], [75, 75, 42])
            self.assertEqual([seg.event.t_capture_ms for seg in segs], [1000, 1077, 1152])
            self.assertEqual(segs[1].event.t_capture_ms, (second_start + 100 * NS_PER_SAMPLE) // 1_000_000)
            self.assertEqual(b"".join(seg.pcm16 for seg in segs), (input_audio * 32768).astype("<i2").tobytes())

    def test_short_noise_and_short_eof_are_discarded(self):
        with self.session() as session:
            audio = np.concatenate([samples(128), samples(32, .8), samples(864), samples(99, .8)])
            self.assertEqual(session.feed(audio, t_first_sample_ns=0), [])
            self.assertEqual(session.finish(), [])
            self.assertEqual(session.retained_events, ())

    def test_gain_and_silence_updates_apply_without_restart_and_invalid_update_is_atomic(self):
        with self.session(vad_silence_ms=700) as session:
            self.assertEqual(session.feed(samples(128, .1), t_first_sample_ns=0), [])
            self.assertEqual(session.configure(mic_gain=5).mic_gain, 5)
            speech = np.concatenate([samples(64, .1), samples(96, .8)])
            self.assertEqual(session.feed(speech, t_first_sample_ns=128_000_000), [])
            self.assertEqual(session.feed(samples(384), t_first_sample_ns=288_000_000), [])
            with self.assertRaises(ValidationError):
                session.configure(vad_silence_ms=350, mic_gain=0)
            self.assertEqual(session.feed(samples(32), t_first_sample_ns=672_000_000), [])
            session.configure(vad_silence_ms=350)
            segment, = session.feed(samples(32), t_first_sample_ns=704_000_000)
            self.assertEqual(segment.event.t_capture_ms, 32)
            self.assertEqual(segment.duration_ms, 320)
            self.assertEqual(np.frombuffer(segment.pcm16, dtype="<i2").max(), 32767)
            self.assertEqual(session.finish(), [])

    def test_length_update_is_used_for_next_segment_and_flush_preserves_partial_frame(self):
        with self.session(min_segment_ms=32, max_segment_ms=128) as session:
            self.assertEqual(session.feed(samples(64, .4), t_first_sample_ns=0), [])
            session.configure(min_segment_ms=40, max_segment_ms=72)
            segs = session.feed(samples(177, .4), t_first_sample_ns=64_000_000) + session.finish()
            self.assertEqual([seg.duration_ms for seg in segs], [128, 72, 41])
            self.assertEqual([seg.event.t_capture_ms for seg in segs], [0, 128, 200])
            self.assertEqual(session.finish(), [])

    def test_bundled_silero_model_accepts_streaming_frames(self):
        vad = SileroVAD()
        for _ in range(4):
            self.assertLess(vad(samples(32)), 0.5)

    def test_raw_microphone_block_reports_time_of_first_sample_not_read_time(self):
        device = AudioDeviceInfo("pulse:input", "Input", "input", 1, 48000, "pulse", "input")
        blocks = []
        with patch("audio_io._find_device", return_value=device):
            mic = ServerAudioCapture(None, 1, None, on_timed_block=lambda *block: blocks.append(block))
        mic._emit_raw_block(b"\0" * (1920 * 2), 48000, 1, 200_000_000)
        (block, timestamp), = blocks
        self.assertEqual(block.size, 640)
        self.assertEqual(timestamp, 160_000_000)
