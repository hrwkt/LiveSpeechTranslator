import asyncio
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from io import BytesIO
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import create_autospec, patch
import wave

import httpx2
from pydantic import ValidationError

from pipeline import AudioPipeline, TelemetryBus, TranslationProvider, TranslationResult, TTSProvider, monotonic_ms
from pipeline_config import CloudSTTConfig, LocalSTTConfig, STTConfig, load_pipeline_config
from stt import MAX_STT_CONTEXT_CHARS
from stt_providers import CloudSTTProvider, LocalSTTProvider, STTError, build_stt_provider, load_glossary_prompt

PCM = b"\x00\x20" * 12000  # 750 ms, wenig Daten, keine Stille


def mock_http(handler):
    client_class = httpx2.AsyncClient
    return patch("stt_providers.httpx2.AsyncClient", side_effect=lambda **options: client_class(
        transport=httpx2.MockTransport(handler), **options,
    ))


def cloud_config(**changes):
    return CloudSTTConfig.model_validate({
        "base_url": "https://stt.example.test/whisper/v1/", "model": "whisper-compatible",
        "cost_usd_per_second": "0.02", "api_key_env": None, **changes,
    })


def whisper_segment(text, score, *, no_speech_prob=0.0):
    return SimpleNamespace(text=text, avg_logprob=score, no_speech_prob=no_speech_prob)


class CloudSTTTests(unittest.IsolatedAsyncioTestCase):
    async def test_multipart_with_pcm_as_wav_and_glossary(self):
        def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "https://stt.example.test/whisper/v1/audio/transcriptions")
            self.assertEqual(request.headers["authorization"], "Bearer cloud-test-token")
            envelope = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
            message = BytesParser(policy=policy.default).parsebytes(envelope + request.content)
            parts = {part.get_param("name", header="content-disposition"): part for part in message.iter_parts()}
            self.assertEqual(parts["model"].get_payload(decode=True), b"whisper-compatible")
            self.assertEqual(parts["language"].get_payload(decode=True), b"de")
            self.assertEqual(parts["response_format"].get_payload(decode=True), b"verbose_json")
            self.assertEqual(parts["prompt"].get_payload(decode=True).decode(), "Psalmen, König David")
            self.assertEqual(parts["file"].get_filename(), "segment.wav")
            self.assertEqual(parts["file"].get_content_type(), "audio/wav")
            with wave.open(BytesIO(parts["file"].get_payload(decode=True)), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
                self.assertEqual(wav.readframes(wav.getnframes()), PCM)
            return httpx2.Response(200, json={
                "text": " Wir lesen aus den Psalmen. ", "confidence": 0.9,
                "segments": [{"avg_logprob": -0.25}, {"avg_logprob": -0.75}, {"avg_logprob": "ungültig"}],
            })

        with patch.dict(os.environ, {"STT_API_KEY": "cloud-test-token"}), mock_http(handler):
            provider = CloudSTTProvider(cloud_config(api_key_env="STT_API_KEY"), prompt="Psalmen, König David")
            result = await provider.transcribe(PCM, source_lang="de")
        self.assertEqual(result.source_text_final, "Wir lesen aus den Psalmen.")
        self.assertEqual(result.confidence, 0.9)
        self.assertEqual(result.avg_logprob, -0.5)
        self.assertEqual(result.model_name, "whisper-compatible")
        self.assertEqual(result.cost_usd, Decimal("0.015"))

    async def test_text_only_json_has_no_synthetic_confidence_or_prompt(self):
        def handler(request):
            self.assertNotIn("authorization", request.headers)
            self.assertNotIn(b'name="prompt"', request.content)
            self.assertIn(b"\r\njson\r\n", request.content)
            return httpx2.Response(200, json={"text": "Amen.", "confidence": 100, "avg_logprob": None})

        with mock_http(handler):
            result = await CloudSTTProvider(cloud_config(response_format="json")).transcribe(PCM, source_lang="de")
        self.assertEqual(result.source_text_final, "Amen.")
        self.assertIsNone(result.confidence)
        self.assertIsNone(result.avg_logprob)

    async def test_transient_error_retries_then_uses_cloud_result(self):
        requests = []

        def handler(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx2.Response(503, text="Never log this response body")
            return httpx2.Response(200, json={"text": "Amen.", "avg_logprob": -0.3})

        with mock_http(handler), self.assertLogs("stt_providers", level="WARNING") as logs:
            result = await CloudSTTProvider(cloud_config(retries=1)).transcribe(PCM, source_lang="de")
        self.assertEqual(len(requests), 2)
        self.assertEqual(result.source_text_final, "Amen.")
        self.assertEqual(result.avg_logprob, -0.3)
        self.assertEqual(result.cost_usd, Decimal("0.015"))
        self.assertIn("HTTP 503", logs.output[0])
        self.assertNotIn("Never log", logs.output[0])

    async def test_deadline_cancels_cloud_and_uses_local_with_same_hint(self):
        cancelled = asyncio.Event()

        async def handler(_request):
            try:
                await asyncio.Future()  # keine Antwort / kein Fortschritt
            finally:
                cancelled.set()

        config = STTConfig(
            provider="cloud", cloud=cloud_config(timeout_s=0.1),
            local=LocalSTTConfig(model="tiny"), glossary_path=Path(__file__).resolve().parents[1] / "glossary.yaml",
        )
        with mock_http(handler), patch("stt.get_whisper_model") as get_model, self.assertLogs("stt_providers") as logs:
            model = get_model.return_value
            model.transcribe.return_value = ([whisper_segment(" Amen.", -0.3)], None)
            result = await build_stt_provider(config).transcribe(PCM, source_lang="de")
        self.assertTrue(cancelled.is_set())
        self.assertIn("Zeitlimit", logs.output[0])
        self.assertIn("lokale STT", logs.output[0])
        get_model.assert_called_once_with("tiny")
        self.assertEqual(model.transcribe.call_args.kwargs["language"], "de")
        self.assertIn("Gethsemane", model.transcribe.call_args.kwargs["hotwords"])
        self.assertEqual(result.model_name, "tiny")
        self.assertEqual(result.source_text_final, "Amen.")
        self.assertEqual(result.cost_usd, Decimal(0))

    async def test_bad_responses_are_sanitized_and_permanent_errors_not_retried(self):
        for status, body in ((401, "test-secret"), (200, "test-secret"), (200, '{"text":42}')):
            requests = []

            def handler(request):
                requests.append(request)
                return httpx2.Response(status, text=body)

            config = STTConfig(provider="cloud", cloud=cloud_config(retries=2), fallback_to_local=False)
            with self.subTest(status=status, body=body), mock_http(handler), self.assertRaises(STTError) as err:
                await build_stt_provider(config).transcribe(PCM, source_lang="de")
            self.assertEqual(len(requests), 1)
            self.assertNotIn("test-secret", str(err.exception))

    async def test_cancelling_the_session_does_not_trigger_fallback(self):
        entered = asyncio.Event()

        async def handler(_request):
            entered.set()
            await asyncio.Future()

        config = STTConfig(provider="cloud", cloud=cloud_config())
        with mock_http(handler), patch("stt.get_whisper_model") as get_model:
            task = asyncio.create_task(build_stt_provider(config).transcribe(PCM, source_lang="de"))
            try:
                await asyncio.wait_for(entered.wait(), 1)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            get_model.assert_not_called()

    async def test_empty_pcm_avoids_upload_and_odd_bytes_are_rejected(self):
        provider = CloudSTTProvider(cloud_config())
        with patch("stt_providers.httpx2.AsyncClient") as client:
            result = await provider.transcribe(b"", source_lang="de")
            with self.assertRaises(ValueError):
                await provider.transcribe(b"\x00", source_lang="de")
        client.assert_not_called()
        self.assertEqual(result.source_text_final, "")
        self.assertEqual(result.cost_usd, Decimal(0))


class LocalSTTTests(unittest.IsolatedAsyncioTestCase):
    async def test_aggregates_text_logprobs_and_configured_cost(self):
        provider = LocalSTTProvider(LocalSTTConfig(model="base", cost_usd_per_second="0.004"))
        with patch("stt.get_whisper_model") as get_model:
            model = get_model.return_value
            model.transcribe.return_value = (iter([
                whisper_segment(" Heute lesen wir", -0.25),
                whisper_segment(" aus den Psalmen. ", -0.75),
                whisper_segment("Nicht gesprochen.", -1.1, no_speech_prob=0.9),
            ]), None)
            result = await provider.transcribe(PCM, source_lang="de")
        get_model.assert_called_once_with("base")
        self.assertIsNone(model.transcribe.call_args.kwargs["hotwords"])
        self.assertFalse(model.transcribe.call_args.kwargs["word_timestamps"])
        self.assertEqual(result.source_text_final, "Heute lesen wir aus den Psalmen.")
        self.assertEqual(result.avg_logprob, -0.5)
        self.assertIsNone(result.confidence)
        self.assertEqual(result.cost_usd, Decimal("0.003"))

    async def test_silence_avoids_model_load(self):
        with patch("stt.get_whisper_model") as get_model:
            result = await LocalSTTProvider().transcribe(bytes(len(PCM)), source_lang="de")
        get_model.assert_not_called()
        self.assertEqual(result.source_text_final, "")
        self.assertIsNone(result.avg_logprob)


class STTConfigTests(unittest.TestCase):
    def test_glossary_is_optional_relative_to_config_and_contains_only_complete_terms(self):
        self.assertEqual(load_glossary_prompt(None), "")
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text("source_lang: de\ntarget_languages: [en]\nmax_context_sentences: 0\n"
                                   "stt:\n  glossary_path: glossary.yaml\n", encoding="utf-8")
            glossary = Path(directory) / "glossary.yaml"
            glossary.write_text(f"bibelbuecher: [1. Korinther, Psalmen]\n"
                                f"eigennamen: [{'x' * (MAX_STT_CONTEXT_CHARS + 1)}, ' Psalmen ', David]\n"
                                "gemeindebegriffe: [Abendmahl]\n", encoding="utf-8")
            config = load_pipeline_config(config_path)
            self.assertEqual(config.stt.glossary_path, glossary)
            self.assertEqual(build_stt_provider(config.stt).prompt, "Psalmen, David, Abendmahl, 1. Korinther")
            glossary.write_text("bibelbuecher: falsch", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "STT-Glossar"):
                build_stt_provider(config.stt)

    def test_cloud_requires_config_and_secrets_are_not_yaml_fields(self):
        with self.assertRaises(ValidationError):
            STTConfig(provider="cloud")
        with self.assertRaises(ValidationError):
            cloud_config(api_key="literal-secret")
        for changes in ({"timeout_s": 0}, {"base_url": "https://secret:pw@example.test"},
                        {"base_url": "https://example.test/v1?token=hidden"}, {"cost_usd_per_second": "-1"}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                cloud_config(**changes)
        with patch.dict(os.environ, {"STT_API_KEY": ""}), self.assertRaisesRegex(ValueError, "STT_API_KEY"):
            CloudSTTProvider(cloud_config(api_key_env="STT_API_KEY"))


@unittest.skipUnless(os.getenv("RUN_STT_AUDIO_TEST") == "1", "Real-Audio-Test: RUN_STT_AUDIO_TEST=1 setzen")
class RealAudioSTTTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_german_speech_through_pipeline(self):
        audio_path = Path(__file__).with_name("fixtures") / "german-navigation.wav"
        with wave.open(str(audio_path), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
            pcm16 = wav.readframes(wav.getnframes())
        translation = create_autospec(TranslationProvider, instance=True, spec_set=True)
        translation.translate.return_value = TranslationResult(translated_text="Test", model_name="mock-mt")
        telemetry = create_autospec(TelemetryBus, instance=True, spec_set=True)
        config = load_pipeline_config().model_copy(update={"stt": STTConfig(local=LocalSTTConfig(model="small"))})
        pipeline = AudioPipeline("test-audio", config=config, translation=translation, telemetry=telemetry,
                                 tts=create_autospec(TTSProvider, instance=True, spec_set=True))
        event = (await pipeline.process_chunk(pcm16, t_capture_ms=monotonic_ms(), target_lang="en",
                                              tts_enabled=False)).event
        self.assertIn("navigationsgerät", event.source_text_final.casefold())
        self.assertIn("baustelle", event.source_text_final.casefold())
        self.assertIsNotNone(event.avg_logprob)
        self.assertGreater(event.latency_ms, 0)
        self.assertEqual(event.cost_usd_stt, Decimal(0))
        self.assertEqual(telemetry.publish.await_count, 2)
        telemetry.publish.assert_any_await(event)
