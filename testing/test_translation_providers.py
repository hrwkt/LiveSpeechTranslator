import asyncio
import json
from decimal import Decimal
from pathlib import Path
import unittest
from unittest.mock import create_autospec, patch

import httpx2
from pydantic import SecretStr

from guardrail import parse_glossary
from pipeline import AudioPipeline, STTProvider, STTResult, TTSProvider, TelemetryBus, monotonic_ms
from pipeline_config import PipelineConfig, TokenPrices, TranslationConfig
from translate import TranslationError
from translation_context import RollingContext, SentencePair, SermonGlossary
from translation_providers import OpenRouterTranslationProvider, calculate_token_usage


class RollingContextTests(unittest.TestCase):
    def test_window_stays_bounded_and_uses_separate_sentence_pairs(self):
        context = RollingContext()
        context.record("ru", "Einleitung.", "Вступление.")
        for i in range(100):
            context.record("en", f"Satz {i}.", f"Sentence {i}.")
        before = context.snapshot("en")
        self.assertEqual(before, tuple(SentencePair(f"Satz {i}.", f"Sentence {i}.") for i in (97, 98, 99)))
        context.record("en", "Es folgt 1. Korinther. Noch ein Satz.", "Next is 1 Corinthians. One more sentence.")
        self.assertEqual(context.snapshot("en"), (
            before[-1], SentencePair("Es folgt 1. Korinther.", "Next is 1 Corinthians."),
            SentencePair("Noch ein Satz.", "One more sentence."),
        ))
        self.assertEqual(context.snapshot("ru"), (SentencePair("Einleitung.", "Вступление."),))
        context.clear()
        self.assertEqual(context.snapshot("en"), ())
        self.assertEqual(context.snapshot("ru"), ())

    def test_disabled_empty_oversized_and_unaligned_context(self):
        disabled = RollingContext(0)
        disabled.record("ru", "Hallo.", "Привет.")
        self.assertEqual(disabled.snapshot("ru"), ())
        context = RollingContext()
        for source, target in (("", "Empty"), ("Erster. Zweiter.", "One sentence."), ("x" * 1001, "One sentence.")):
            context.record("en", source, target)
        self.assertEqual(context.snapshot("en"), ())

    def test_all_standard_bible_books_have_both_translations(self):
        root = Path(__file__).resolve().parents[1]
        books = parse_glossary((root / "glossary.yaml").read_text(encoding="utf-8")).bibelbuecher
        self.assertEqual(len(set(books)), 66)
        glossary = SermonGlossary(root / "translation_glossary.yaml")
        for book in books:
            with self.subTest(book=book):
                for lang in ("en", "ru"):
                    terms = glossary.relevant(lang, f"Wir lesen aus {book}.", ())
                    self.assertEqual(set(terms), {book})
        self.assertEqual(glossary.relevant("en", "1. Johannes und Johannes", ()), {
            "1. Johannes": "1 John", "Johannes": "John",
        })

    def test_glossary_looks_at_current_and_previous_german_text_only(self):
        glossary = SermonGlossary(Path(__file__).resolve().parents[1] / "translation_glossary.yaml")
        context = (SentencePair("Wir lesen aus 1. Korinther.", "Exodus"),)
        self.assertEqual(glossary.relevant("en", "JESUS  Christus in Gethsemanekirche", context), {
            "Jesus Christus": "Jesus Christ", "1. Korinther": "1 Corinthians",
        })
        self.assertEqual(glossary.relevant("ru", "2. Mose", context)["2. Mose"], "Исход")


class TokenCostTests(unittest.TestCase):
    prices = TokenPrices(prompt="0.40", completion="1.60")

    def test_api_cost_including_zero_overrides_price_table(self):
        for cost in ("0", "0.0000000123456789"):
            usage = calculate_token_usage({"prompt_tokens": 123, "completion_tokens": 45, "cost": cost}, self.prices)
            self.assertEqual((usage.prompt_tokens, usage.completion_tokens), (123, 45))
            self.assertEqual((usage.cost_usd, usage.mt_cost_source), (Decimal(cost), "api"))

    def test_price_table_multiplies_input_and_output_separately(self):
        usage = calculate_token_usage({"prompt_tokens": 123, "completion_tokens": 45, "cost": "NaN"}, self.prices)
        self.assertEqual((usage.cost_usd, usage.mt_cost_source), (Decimal("0.0001212"), "price_table"))

    def test_unavailable_cost_is_not_reported_as_api_zero(self):
        for data, prices in ((None, self.prices), ({"prompt_tokens": True, "completion_tokens": -1}, self.prices),
                             ({"prompt_tokens": 10, "completion_tokens": 20}, None)):
            with self.subTest(data=data):
                usage = calculate_token_usage(data, prices)
                self.assertEqual(usage.cost_usd, Decimal(0))
                self.assertEqual(usage.mt_cost_source, "unavailable")


class OpenRouterPipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = PipelineConfig(
            source_lang="de", target_languages=("ru", "en"), openrouter_api_key=SecretStr("test-key"),
            translation=TranslationConfig(
                models={"ru": "test/russian", "en": "test/english"},
                glossary_path=Path(__file__).resolve().parents[1] / "translation_glossary.yaml",
                prices_usd_per_million_tokens={"actual/english": TokenCostTests.prices},
            ),
        )
        self.stt = create_autospec(STTProvider, instance=True)
        self.tts = create_autospec(TTSProvider, instance=True)
        self.bus = create_autospec(TelemetryBus, instance=True)
        self.pipeline = AudioPipeline("test", stt=self.stt, tts=self.tts, telemetry=self.bus, config=self.config)

    def mock_transport(self, handler):
        client_class = httpx2.AsyncClient
        transport = httpx2.MockTransport(handler)
        return patch("translation_providers.httpx2.AsyncClient",
                     side_effect=lambda **kwargs: client_class(transport=transport, **kwargs))

    async def test_calls_overlap_and_events_keep_model_context_latency_and_cost_per_language(self):
        both_started = asyncio.Event()
        requests = []
        targets = {"test/russian": "ru", "test/english": "en"}
        texts = {"ru": "Иисус Христос говорит.", "en": "Jesus Christ is speaking."}

        async def handle(request):
            self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            payload = json.loads(request.content)
            lang = targets[payload["model"]]
            self.assertIn("Predigt", payload["messages"][0]["content"])
            user_data = json.loads(payload["messages"][1]["content"])
            requests.append((lang, user_data))
            if len(requests) == 2:
                both_started.set()
            # Keine der beiden Anfragen kann vor dem Start der anderen enden.
            await both_started.wait()
            usage = {"prompt_tokens": 100, "completion_tokens": 25}
            return httpx2.Response(200, json={
                "model": f"actual/{'english' if lang == 'en' else 'russian'}",
                "choices": [{"message": {"content": texts[lang]}, "finish_reason": "stop"}],
                "usage": usage if lang == "en" else usage | {"cost": 0.000123456789},
            })

        self.stt.transcribe.return_value = STTResult(source_text_final="Jesus Christus spricht.", model_name="stt")
        with self.mock_transport(handle):
            first = await asyncio.wait_for(self.pipeline.process_chunk(
                b"pcm", t_capture_ms=monotonic_ms(), target_lang="en", tts_enabled=False,
            ), timeout=2)
            self.stt.transcribe.return_value = STTResult(source_text_final="Wir hören zu.", model_name="stt")
            await self.pipeline.process_chunk(b"pcm", t_capture_ms=monotonic_ms(), target_lang="en", tts_enabled=False)

        en, ru = first.event, first.additional_events[0]
        self.assertEqual(self.stt.transcribe.await_count, 2)
        self.tts.synthesize.assert_not_awaited()
        self.assertEqual((en.target_lang, ru.target_lang), ("en", "ru"))
        self.assertEqual(en.chunk_id, ru.chunk_id)
        self.assertEqual((en.mt_cost_source, en.cost_usd_mt), ("price_table", Decimal("0.00008")))
        self.assertEqual((ru.mt_cost_source, ru.cost_usd_mt), ("api", Decimal("0.000123456789")))
        self.assertEqual(en.cumulative_session_cost_usd, Decimal("0.000203456789"))
        for event in (en, ru):
            self.bus.publish.assert_any_await(event)
            self.assertEqual((event.prompt_tokens, event.completion_tokens), (100, 25))
            self.assertGreaterEqual(event.mt_latency_ms, 0)
            self.assertEqual(event.translated_text, texts[event.target_lang])
            self.assertIn("actual/", event.model_names["mt"])
        self.assertEqual({lang: item["context"] for lang, item in requests[:2]}, {"ru": [], "en": []})
        for lang, data in requests[2:]:
            self.assertEqual(data["context"], [{"source_text": "Jesus Christus spricht.", "translated_text": texts[lang]}])
            self.assertIn("Jesus Christus", data["glossary"])

    async def test_failure_in_one_language_preserves_other_event_and_does_not_enter_context(self):
        async def handle(request):
            data = json.loads(request.content)
            user_data = json.loads(data["messages"][1]["content"])
            if data["model"] == "test/russian":
                self.assertEqual(user_data["context"], [])
                return httpx2.Response(429, json={"error": {"message": "private details"}})
            return httpx2.Response(200, json={"choices": [{"message": {"content": "Hello."}}]})

        self.stt.transcribe.return_value = STTResult(source_text_final="Hallo.", model_name="stt")
        with self.mock_transport(handle):
            first = await self.pipeline.process_chunk(b"pcm", t_capture_ms=monotonic_ms(), target_lang="ru")
            await self.pipeline.process_chunk(b"pcm", t_capture_ms=monotonic_ms(), target_lang="ru")
        self.assertIn("HTTP 429", first.event.translation_error)
        self.assertNotIn("private details", first.event.translation_error)
        self.assertIsNone(first.event.translated_text)
        self.assertEqual(first.additional_events[0].translated_text, "Hello.")
        self.tts.synthesize.assert_not_awaited()

    async def test_rejects_truncated_translation(self):
        async def handle(_request):
            return httpx2.Response(200, json={"choices": [{"finish_reason": "length", "message": {"content": "Hi"}}]})

        provider = OpenRouterTranslationProvider(self.config.translation, self.config.openrouter_api_key)
        with self.mock_transport(handle), self.assertRaises(TranslationError):
            await provider.translate("Guten Tag.", source_lang="de", target_lang="en")
