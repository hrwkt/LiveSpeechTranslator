"""30 Sekunden Mock-Predigt durch den tatsächlichen WebSocket-Livepfad."""

import asyncio
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import main
from guardrail import parse_glossary
from pipeline import STTResult, TranslationResult
from pipeline_config import CloudSTTConfig
from settings import SettingsStore
from stt import WordTimings
from testing.test_sentence_translation import InteractiveWebSocket, audio, control

SERMON = (
    "Wir gehen mit Jesus nach Gethsemani.",
    "Auch in der Stille ist Gott uns nahe.",
    "Wir hören auf sein Wort und schenken einander Geduld.",
    "Wir danken für die Hoffnung, die uns trägt.",
    "So gehen wir in Frieden in die kommende Woche.",
    "Der Herr segne und behüte euch."
)


class LiveSermonTests(unittest.IsolatedAsyncioTestCase):
    async def test_thirty_seconds_through_live_pipeline(self):
        ws = InteractiveWebSocket()
        ws.incoming.put_nowait(control("config", live_targets=["ru", "en"], output_mode="server",
                                      translation={"provider": "openrouter"}))
        ws.incoming.put_nowait(control("audio_start"))
        translated_inputs, voiced = [], []
        started, release = threading.Event(), threading.Event()
        agent = main.pipeline_config.agent.model_copy(update={"tuning": "auto", "every_n_sentences": 2})
        config = main.pipeline_config.model_copy(update={"agent": agent})

        class MT:
            async def translate(self, text, *, source_lang, target_lang, context):
                translated_inputs.append((target_lang, text))
                return TranslationResult(model_name="mock-mt", translated_text=f"{target_lang}: {text}",
                                         cost_usd="0.001" if target_lang == "ru" else "0.002", mt_cost_source="api")

        def stt(pcm, *args, **kwargs):
            index = abs(int.from_bytes(pcm[:2], "little", signed=True))
            index = 0 if index == 32767 else index
            words = WordTimings([(SERMON[index], 5.0)])
            words.avg_logprob = -1.0 if index == 0 else -0.1
            return words, "de"

        def tts(text, voice):
            voiced.append(text)
            return b"mock-wav", 16000, voice

        from guardrail import inspect

        def slow_agent(review, *args):
            if "Gethsemani" in review.text:
                started.set()
                release.wait(5)
            return inspect(review, *args)

        async def feed(i):
            ws.incoming.put_nowait(control("audio_clock", client_capture_ms=1000 + 5000 * i, age_ms=5000))
            ws.incoming.put_nowait(audio((32767 if i == 0 else i).to_bytes(2, "little") * (5 * 16000)))
            ws.incoming.put_nowait(control("audio_end" if i == 5 else "audio_check", at_pause=True))
            async with asyncio.timeout(3):
                while len([m for m in ws.sent if m["type"] == "audio_meta"]) <= i:
                    await asyncio.sleep(0.001)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("main.settings_store", SettingsStore(Path(directory) / "settings.json")),
            patch("main.pipeline_config", config),
            patch("main.transcribe_pcm16", side_effect=stt),
            patch("main.openrouter_provider", return_value=MT()),
            patch("main.synthesize_wav", side_effect=tts),
            patch("main.server_player") as player,
            patch("guardrail.inspect", side_effect=slow_agent),
            self.assertLogs(main.logger.name, level="INFO") as audit,
        ):
            player.enqueue.side_effect = lambda *args, on_started, **kwargs: on_started()
            task = asyncio.create_task(main.ws_translate(ws))
            try:
                await feed(0)
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                await feed(1)  # TTS und neuer Text laufen trotz blockierter Agent-Prüfung weiter.
                self.assertFalse(any(m["type"] == "agent_review" for m in ws.sent))
                release.set()
                review = await ws.wait_for(type="agent_review")
                self.assertEqual({(c["field"], c["action"], c["old"], c["new"]) for c in review["changes"]}, {
                    ("transcript", "annotation", "Gethsemani", "Gethsemane"),
                    ("mic_gain", "applied", 1.0, 0.95),
                })
                self.assertEqual(review["actor"], "guardrail/rules-v1")
                for i in range(2, 6):
                    await feed(i)
                async with asyncio.timeout(3):
                    while len([m for m in ws.sent if m["type"] == "agent_review"]) < 4:
                        await asyncio.sleep(0.001)
            finally:
                release.set()
                ws.incoming.put_nowait({"type": "websocket.disconnect"})
                await asyncio.wait_for(task, 3)

        transcripts = [m for m in ws.sent if m["type"] == "transcript"]
        self.assertEqual([m["text"] for m in transcripts], list(SERMON))
        self.assertEqual([m["client_capture_ms"] for m in transcripts], list(range(1000, 31000, 5000)))
        self.assertEqual(set(translated_inputs), {(lang, text) for lang in ("ru", "en") for text in SERMON})
        self.assertEqual(voiced, [f"ru: {text}" for text in SERMON])
        latencies = [m["ms"] for m in ws.sent if m["type"] == "output_latency" and m["kind"] == "audio"]
        self.assertEqual(len(latencies), 6)
        self.assertTrue(all(ms >= 4999 for ms in latencies))
        ledger = [m for m in ws.sent if m["type"] == "session_costs"][-1]
        self.assertEqual((ledger["usd"], ledger["eur"]), ("0.018", "0.01656"))
        self.assertEqual({r["stage"] for r in ledger["rows"]}, {"stt", "mt-ru", "mt-en", "tts", "agent"})
        self.assertTrue(any("Gethsemani" in line and "Gethsemane" in line for line in audit.output))

    async def test_switch_to_offline_and_disable_all_target_languages(self):
        ws = InteractiveWebSocket()
        pcm = b"\0\0" * 16000

        class STT:
            async def transcribe(self, *_args, **_kwargs):
                return STTResult(model_name="mock-cloud", provider="cloud", source_text_final="Cloudtext.", cost_usd="0.25")

        config = main.pipeline_config.model_copy(update={"stt": main.pipeline_config.stt.model_copy(update={
            "cloud": CloudSTTConfig(base_url="https://example.invalid", cost_usd_per_second="0.25"),
        })})
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("main.settings_store", SettingsStore(Path(directory) / "settings.json")),
            patch("main.pipeline_config", config),
            patch("main.build_stt_provider", return_value=STT()) as cloud,
            patch("main.transcribe_pcm16", return_value=([("Lokaler Text.", 1.0)], "de")) as local,
            patch("main.OfflineTranslationProvider.translate", return_value=TranslationResult(
                model_name="Argos Translate/de-en", translated_text="Local text.")) as mt,
            patch("main.openrouter_provider") as forbidden,
        ):
            task = asyncio.create_task(main.ws_translate(ws))
            try:
                for msg in (control("config", live_backend="cloud", live_targets=[], tts_enabled=False),
                            control("audio_start"), audio(pcm), control("audio_end")):
                    ws.incoming.put_nowait(msg)
                await ws.wait_for(type="transcript", text="Cloudtext.")
                first = next(event for event in ws.sent if event["type"] == "session_costs")
                self.assertEqual((first["rows"][0]["model"], first["usd"]), ("Cloud-STT/mock-cloud", "0.25"))
                for msg in (control("config", live_backend="local", live_targets=["en"]), control("audio_start"),
                            audio(pcm), control("audio_end")):
                    ws.incoming.put_nowait(msg)
                event = await ws.wait_for(type="translation", target_lang="en")
                self.assertEqual(event["provider"], "argos")
                self.assertEqual([m["target_lang"] for m in ws.sent if m["type"] == "translation"], ["en"])
            finally:
                ws.incoming.put_nowait({"type": "websocket.disconnect"})
                await asyncio.wait_for(task, 3)
            cloud.assert_called_once()
            local.assert_called_once()
            mt.assert_awaited_once()
            forbidden.assert_not_called()

    def test_glossary_rejects_rewrites_and_non_glossary_targets(self):
        for bad in (
            "eigennamen: [Gethsemane]\nkorrekturen: {Gemeinde: Gethsemane}",
            "korrekturen: {Gethsemani: Gethsemane}",
            "eigennamen: &items [Gethsemane]\ngemeindebegriffe: *items",
        ):
            with self.assertRaises(ValueError):
                parse_glossary(bad)
