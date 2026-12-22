import json
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest
from unittest.mock import create_autospec, patch

import numpy as np
from pydantic import ValidationError

from audio_capture import AudioCaptureSession
from chunk_events import ChunkEvent
from pipeline import (
    AudioPipeline, ModelUsage, STTProvider, STTResult, TelemetryBus, TranslationProvider,
    TranslationResult, TTSProvider, TTSResult,
)
from pipeline_config import PipelineConfig, TTSConfig, load_pipeline_config
from translation_context import SentencePair


class ChunkEventTests(unittest.TestCase):
    def setUp(self):
        self.fields = {"chunk_id": "chunk-1", "session_id": "session-1", "t_capture_ms": 100,
                       "target_lang": "ru"}

    def test_capture_only_has_no_latency(self):
        event = ChunkEvent(**self.fields)
        self.assertIsNone(event.end_to_end_latency_ms)
        self.assertIsNone(event.latency_ms)
        self.assertIsNone(event.audio_ref_path)
        self.assertEqual(event.cumulative_session_cost_usd, Decimal("0"))

    def test_serialized_event_has_both_latency_and_costs(self):
        event = ChunkEvent(**self.fields, t_stt_done_ms=120, t_mt_done_ms=150,
                           confidence=0.8, avg_logprob=-0.2,
                           audio_ref_path="segments/chunk-1.wav", cost_usd_mt="0.0001",
                           model_names={"mt": "mock-mt"},
                           cumulative_session_cost_by_stage_model_usd={"mt": {"mock-mt": "0.0003"}})
        payload = json.loads(event.model_dump_json())
        self.assertEqual(payload["latency_ms"], 20)
        self.assertEqual(payload["end_to_end_latency_ms"], 50)
        self.assertEqual((payload["confidence"], payload["avg_logprob"]), (0.8, -0.2))
        self.assertEqual(payload["cost_usd_mt"], "0.0001")
        self.assertEqual(payload["cumulative_session_cost_usd"], "0.0003")
        self.assertEqual(payload["audio_ref_path"], "segments/chunk-1.wav")

    def test_rejects_invalid_fields(self):
        for invalid in (
            {"chunk_id": " "}, {"session_id": ""}, {"target_lang": "fr"},
            {"t_capture_ms": -1}, {"t_capture_ms": 1.5},
            {"t_stt_done_ms": 99}, {"t_stt_done_ms": 150, "t_mt_done_ms": 149},
            {"t_mt_done_ms": 200}, {"t_stt_done_ms": 120, "t_tts_done_ms": 300},
            {"cost_usd_stt": "-0.01"}, {"cost_usd_stt": "NaN"},
            {"cost_usd_agent": "0.1"}, {"model_names": {"other": "mock"}},
            {"cumulative_session_cost_by_stage_model_usd": {"mt": {"mock": "Infinity"}}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                ChunkEvent.model_validate(self.fields | invalid)


class AudioPipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stt = create_autospec(STTProvider, instance=True, spec_set=True)
        self.mt = create_autospec(TranslationProvider, instance=True, spec_set=True)
        self.tts = create_autospec(TTSProvider, instance=True, spec_set=True)
        self.bus = create_autospec(TelemetryBus, instance=True, spec_set=True)
        self.stt.transcribe.return_value = STTResult(
            source_text_draft="Hal", source_text_final="Hallo.", model_name="mock-stt", cost_usd="0.001",
            confidence=0.91, avg_logprob=-0.3,
        )
        self.mt.translate.return_value = TranslationResult(
            translated_text="Hello.", model_name="shared-model", cost_usd="0.002",
        )
        self.tts.synthesize.return_value = TTSResult(
            audio_wav=b"wav", model_name="shared-model", cost_usd="0.003",
        )
        self.pipeline = self.make_pipeline("session-1", [110, 130, 131, 140, 141, 150, 200,
                                                         310, 330, 331, 350, 351, 360])

    def make_pipeline(self, session_id, ticks):
        config = PipelineConfig(source_lang="de", target_languages=("ru", "en"),
                                vad_silence_ms=700, max_context_sentences=1)
        return AudioPipeline(session_id, stt=self.stt, translation=self.mt, tts=self.tts,
                             telemetry=self.bus, clock_ms=iter(ticks).__next__, config=config)

    async def test_pipeline_uses_tts_or_mt_latency_and_accumulates_exact_costs(self):
        first = await self.pipeline.process_chunk(
            b"pcm", target_lang="en", t_capture_ms=100, audio_ref_path="first.wav",
            agent_usage=ModelUsage(model_name="agent-a", cost_usd="0.0001"),
        )
        self.mt.translate.return_value = TranslationResult(
            translated_text="Привет.", model_name="mock-mt-b", cost_usd="0.0012",
        )
        second = await self.pipeline.process_chunk(b"pcm", target_lang="ru", t_capture_ms=300,
                                                   tts_enabled=False)

        one, two = first.event, second.event
        self.assertNotEqual(one.chunk_id, two.chunk_id)
        self.assertEqual(one.session_id, two.session_id)
        self.assertEqual((one.t_stt_done_ms, one.t_mt_done_ms, one.t_tts_done_ms), (130, 150, 200))
        self.assertEqual(one.end_to_end_latency_ms, 100)
        self.assertEqual(two.end_to_end_latency_ms, 50)
        self.assertIsNone(two.t_tts_done_ms)
        self.assertEqual(one.cumulative_session_cost_usd, Decimal("0.0081"))
        self.assertEqual(two.cumulative_session_cost_usd, Decimal("0.0115"))
        self.assertEqual(two.cumulative_session_cost_by_stage_model_usd, {
            "stt": {"mock-stt": Decimal("0.002")},
            "mt": {"shared-model": Decimal("0.004"), "mock-mt-b": Decimal("0.0024")},
            "tts": {"shared-model": Decimal("0.003")}, "agent": {"agent-a": Decimal("0.0001")},
        })
        self.assertEqual((one.source_text_draft, one.source_text_final), ("Hal", "Hallo."))
        self.assertEqual((one.confidence, one.avg_logprob), (0.91, -0.3))
        self.assertEqual(one.latency_ms, 30)
        self.assertEqual(one.cost_usd_stt, Decimal("0.001"))
        self.assertEqual((one.cost_usd_agent, two.cost_usd_agent), (Decimal("0.0001"), Decimal("0")))
        self.assertEqual((first.audio_wav, second.audio_wav), (b"wav", None))
        self.assertEqual(one.audio_ref_path, "first.wav")
        self.stt.transcribe.assert_awaited_with(b"pcm", source_lang="de")
        self.mt.translate.assert_any_await("Hallo.", source_lang="de", target_lang="ru",
                                           context=(SentencePair("Hallo.", "Hello."),))
        self.tts.synthesize.assert_awaited_once_with("Hello.", target_lang="en")
        also_ru, = first.additional_events
        also_en, = second.additional_events
        self.assertEqual((also_ru.target_lang, also_ru.chunk_id), ("ru", one.chunk_id))
        self.assertEqual(also_ru.cost_usd_stt, Decimal(0))  # STT nur einmal abrechnen
        self.assertEqual(also_en.cumulative_session_cost_usd, two.cumulative_session_cost_usd)
        self.assertEqual([call.args[0] for call in self.bus.publish.await_args_list], [one, also_ru, two, also_en])

    async def test_reference_mode_passes_original_chunk_path(self):
        config = PipelineConfig(
            source_lang="de", target_languages=("ru", "en"), vad_silence_ms=700,
            tts=TTSConfig(mode="reference_prosody", reference_prosody_enabled=True),
        )
        pipeline = AudioPipeline(
            "session-reference", stt=self.stt, translation=self.mt, tts=self.tts, telemetry=self.bus,
            clock_ms=iter([110, 130, 131, 140, 141, 150, 200]).__next__, config=config,
        )
        await pipeline.process_chunk(
            b"pcm", target_lang="en", t_capture_ms=100, audio_ref_path="original.wav",
        )
        self.tts.synthesize.assert_awaited_once_with(
            "Hello.", target_lang="en", mode="reference_prosody", audio_ref_path="original.wav",
        )

    async def test_tts_failure_still_publishes_translated_text_and_zero_tts_cost(self):
        self.tts.synthesize.side_effect = RuntimeError("TTS unavailable")
        pipeline = self.make_pipeline("session-tts-error", [110, 130, 131, 140, 141, 150])
        result = await pipeline.process_chunk(b"pcm", target_lang="en", t_capture_ms=100)

        self.assertEqual(result.event.translated_text, "Hello.")
        self.assertEqual(result.event.tts_error, "TTS unavailable")
        self.assertIsNone(result.event.t_tts_done_ms)
        self.assertEqual(result.event.cost_usd_tts, Decimal(0))
        self.assertIsNone(result.audio_wav)
        self.assertEqual(self.bus.publish.await_count, 2)
        self.bus.publish.assert_any_await(result.event)

    async def test_capture_segment_keeps_event_identity_and_wav_reference(self):
        with AudioCaptureSession(session_id="session-1", target_lang="en", vad=lambda _frame: 1.0) as capture:
            self.assertEqual(capture.feed(np.zeros(16 * 320, np.float32), t_first_sample_ns=100_500_000), [])
            segment, = capture.finish()
            result = await self.pipeline.process_segment(segment)
            event = result.event
            self.assertEqual(event.chunk_id, segment.event.chunk_id)
            self.assertEqual(event.t_capture_ms, 100)
            self.assertEqual(event.audio_ref_path, segment.event.audio_ref_path)
            self.assertEqual(event.end_to_end_latency_ms, 100)
            self.assertTrue(Path(event.audio_ref_path).exists())
            self.stt.transcribe.assert_awaited_once_with(segment.pcm16, source_lang="de")
            self.assertEqual(self.bus.publish.await_count, 2)
            self.bus.publish.assert_any_await(event)
        self.assertFalse(Path(event.audio_ref_path).exists())

    async def test_draft_only_publishes_without_mt_or_tts_and_sessions_are_isolated(self):
        pipeline_b = self.make_pipeline("session-2", [310, 330])
        self.stt.transcribe.return_value = STTResult(source_text_draft="Hal", model_name="mock-stt",
                                                    cost_usd="0.001")
        first = await self.pipeline.process_chunk(b"pcm", target_lang="en", t_capture_ms=100)
        second = await pipeline_b.process_chunk(b"pcm", target_lang="en", t_capture_ms=300)
        self.mt.translate.assert_not_awaited()
        self.tts.synthesize.assert_not_awaited()
        for result in (first, second):
            self.assertEqual(result.event.source_text_draft, "Hal")
            self.assertIsNone(result.event.source_text_final)
            self.assertIsNone(result.event.end_to_end_latency_ms)
            self.assertEqual(result.event.cumulative_session_cost_usd, Decimal("0.001"))
        self.assertEqual(second.event.session_id, "session-2")

    async def test_uses_only_the_configured_number_of_context_sentences(self):
        pipeline = self.make_pipeline("context", [110, 120, 121, 125, 126, 130] * 3)
        for sentence in ("Eins.", "Zwei.", "Drei."):
            self.stt.transcribe.return_value = STTResult(source_text_final=sentence, model_name="mock")
            await pipeline.process_chunk(b"pcm", t_capture_ms=100, target_lang="en", tts_enabled=False)
        self.assertEqual([call.kwargs["context"] for call in self.mt.translate.await_args_list
                          if call.kwargs["target_lang"] == "en"],
                         [(), (SentencePair("Eins.", "Hello."),), (SentencePair("Zwei.", "Hello."),)])


class PipelineConfigTests(unittest.TestCase):
    def test_defaults_and_secret_handling(self):
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-secret"}):
            config = load_pipeline_config()
        self.assertEqual(config.source_lang, "de")
        self.assertEqual(config.target_languages, ("ru", "en"))
        self.assertEqual((config.vad_silence_ms, config.max_context_sentences), (700, 3))
        self.assertEqual(config.openrouter_api_key.get_secret_value(), "test-secret")
        self.assertNotIn("openrouter_api_key", config.model_dump())
        self.assertNotIn("test-secret", repr(config))

    def test_rejects_invalid_threshold_and_keys_in_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("source_lang: de\ntarget_languages: [en, ru]\nvad_silence_ms: 0\n"
                            "max_context_sentences: -1\n", encoding="utf-8")
            with self.assertRaises(ValidationError) as error:
                load_pipeline_config(path)
            self.assertEqual({item["loc"] for item in error.exception.errors()},
                             {("vad_silence_ms",), ("max_context_sentences",)})
            path.write_text("openrouter_api_key: must-not-appear\n", encoding="utf-8")
            with self.assertRaises(ValueError) as error:
                load_pipeline_config(path)
            self.assertNotIn("must-not-appear", str(error.exception))
