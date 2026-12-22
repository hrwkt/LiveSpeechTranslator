import asyncio
from decimal import Decimal
import io
import unittest
import wave

from pipeline import TTSResult
from pipeline_config import TTSConfig
from tts_output import TTSOutputJob, TTSOutputQueues
from tts_providers import TTSError, build_tts_provider


def wav_bytes(*, frames=16000, sample_rate=16000):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * frames)
    return output.getvalue()


class TTSProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_stable_voice_is_default_and_uses_separate_language_voices(self):
        calls = []

        def synthesize(text, voice_id):
            calls.append((text, voice_id))
            return wav_bytes(), 16000, voice_id

        config = TTSConfig(cost_usd_per_second="0.5")
        provider = build_tts_provider(config, synthesizer=synthesize)
        ru = await provider.synthesize("Привет", target_lang="ru", audio_ref_path="ignored.wav")
        en = await provider.synthesize("Hello", target_lang="en")

        self.assertEqual(calls, [
            ("Привет", "piper:ru_RU-irina-medium"),
            ("Hello", "piper:en_US-lessac-medium"),
        ])
        self.assertEqual((ru.cost_usd, en.cost_usd), (Decimal("0.5"), Decimal("0.5")))
        self.assertEqual(ru.model_name, "piper:ru_RU-irina-medium")
        self.assertEqual(en.sample_rate, 16000)

    async def test_reference_mode_requires_flag_provider_and_original_path(self):
        disabled = build_tts_provider(TTSConfig())
        with self.assertRaisesRegex(TTSError, "deaktiviert"):
            await disabled.synthesize(
                "Hello", target_lang="en", mode="reference_prosody", audio_ref_path="chunk.wav",
            )

        enabled_without_provider = build_tts_provider(TTSConfig(reference_prosody_enabled=True))
        with self.assertRaisesRegex(TTSError, "kein Provider"):
            await enabled_without_provider.synthesize(
                "Hello", target_lang="en", mode="reference_prosody", audio_ref_path="chunk.wav",
            )

        class ReferenceProvider:
            def __init__(self):
                self.call = None

            async def synthesize(self, text, *, target_lang, mode="stable_voice", audio_ref_path=None):
                self.call = (text, target_lang, mode, audio_ref_path)
                return TTSResult(audio_wav=b"reference", model_name="clone", cost_usd="0.01")

        reference = ReferenceProvider()
        provider = build_tts_provider(
            TTSConfig(mode="reference_prosody", reference_prosody_enabled=True), reference_provider=reference,
        )
        result = await provider.synthesize("Hello", target_lang="en", audio_ref_path="chunk.wav")
        self.assertEqual(reference.call, ("Hello", "en", "reference_prosody", "chunk.wav"))
        self.assertEqual(result.cost_usd, Decimal("0.01"))

        with self.assertRaisesRegex(TTSError, "audio_ref_path"):
            await provider.synthesize("Hello", target_lang="en", mode="reference_prosody")


class TTSOutputQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_languages_are_independent_and_jobs_never_overtake_or_stop_after_error(self):
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        played = []
        errors = []

        class Provider:
            async def synthesize(self, text, *, target_lang, mode="stable_voice", audio_ref_path=None):
                if text == "first":
                    first_started.set()
                    await release_first.wait()
                if text == "bad":
                    raise TTSError("broken")
                return TTSResult(audio_wav=text.encode(), model_name="test")

        async def on_audio(job, result, started_ms, done_ms):
            self.assertLessEqual(started_ms, done_ms)
            played.append((job.target_lang, job.text))

        async def on_error(job, exc):
            errors.append((job.target_lang, job.text, str(exc)))

        queues = TTSOutputQueues(on_audio, on_error)
        provider = Provider()
        for lang, text in (("ru", "first"), ("ru", "second"), ("en", "english"), ("ru", "bad"), ("ru", "last")):
            queues.enqueue(TTSOutputJob(provider=provider, text=text, target_lang=lang))
        await asyncio.wait_for(first_started.wait(), 1)
        async with asyncio.timeout(1):
            while ("en", "english") not in played:
                await asyncio.sleep(0.01)
        self.assertNotIn(("ru", "second"), played)

        release_first.set()
        await queues.aclose(drain=True)
        self.assertEqual([text for lang, text in played if lang == "ru"], ["first", "second", "last"])
        self.assertEqual(errors, [("ru", "bad", "broken")])
