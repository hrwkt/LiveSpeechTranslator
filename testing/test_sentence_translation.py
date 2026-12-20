import asyncio
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from main import ws_translate
from sentences import completed_sentences
from settings import SettingsStore
from stt import STT_CONTEXT_DEFAULT


def control(kind, **fields):
    return {"type": "websocket.receive", "text": json.dumps({"type": kind, **fields})}


def audio(pcm):
    return {"type": "websocket.receive", "bytes": pcm}


class FakeWebSocket:
    def __init__(self, messages):
        self.messages = iter([*messages, {"type": "websocket.disconnect"}])
        self.sent = []

    async def accept(self):
        pass

    async def receive(self):
        return next(self.messages)

    async def send_json(self, message):
        self.sent.append(message)


class InteractiveWebSocket(FakeWebSocket):
    def __init__(self):
        super().__init__([])
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()

    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, message):
        await super().send_json(message)
        self.outgoing.put_nowait(message)

    async def send_bytes(self, data):
        pass

    async def wait_for(self, **fields):
        async with asyncio.timeout(2):
            while True:
                message = await self.outgoing.get()
                if all(message.get(key) == value for key, value in fields.items()):
                    return message


class SentenceTests(unittest.TestCase):
    def test_abbreviation_decimal_and_open_remainder(self):
        words = [("Dr. Ada misst 3.5 Liter.", 2.0), (" Und dann", 3.0)]
        self.assertEqual(
            completed_sentences(words, allow_final=True), [("Dr. Ada misst 3.5 Liter.", 2.0)]
        )

    def test_ellipsis_and_quoted_sentence(self):
        words = [("Na ja... „Wirklich?“", 2.0), (" Ja!", 3.0)]
        self.assertEqual(
            completed_sentences(words, allow_final=True),
            [("Na ja... „Wirklich?“", 2.0), ("Ja!", 3.0)],
        )

    def test_chinese_sentences_do_not_need_spaces(self):
        words = [("你好！", 1.0), ("再见。", 2.0)]
        self.assertEqual(completed_sentences(words, allow_final=True), words)


class AudioStreamTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.settings_directory = tempfile.TemporaryDirectory()
        settings = SettingsStore(Path(self.settings_directory.name) / "settings.json")
        self.settings_patch = patch("main.settings_store", settings)
        self.settings_patch.start()

    def tearDown(self):
        self.settings_patch.stop()
        self.settings_directory.cleanup()

    async def test_live_checks_keep_unfinished_audio_and_emit_sentences_once(self):
        first = b"\x01\x00" * 16000
        second = b"\x02\x00" * 16000
        third = b"\x03\x00" * 16000
        fourth = b"\x04\x00" * 16000
        ws = FakeWebSocket([
            control("config", tts_enabled=False),
            control("audio_start"),
            audio(first), control("audio_check", at_pause=True),
            audio(second), control("audio_check"),
            audio(third), control("audio_check"),
            audio(fourth), control("audio_end"),
        ])
        with patch("main.transcribe_pcm16", side_effect=[
            ([("Das ist", 1.0)], "de"),
            ([("Das ist der erste Satz.", 2.0)], "de"),
            ([("Das ist der erste Satz.", 2.0), (" Der zweite", 3.0)], "de"),
            ([("Der zweite folgt.", 2.0)], "de"),
        ]) as stt, patch("main.translate_text", side_effect=lambda text, *_, **__: text):
            await ws_translate(ws)

        self.assertEqual([call.args[0] for call in stt.call_args_list], [
            first, first + second, first + second + third, third + fourth,
        ])
        self.assertEqual(
            [msg["state"] for msg in ws.sent if msg.get("state") == "waiting_sentence"],
            ["waiting_sentence", "waiting_sentence"],
        )
        for kind in ("transcript", "translation"):
            self.assertEqual([msg["text"] for msg in ws.sent if msg["type"] == kind], [
                "Das ist der erste Satz.", "Der zweite folgt.",
            ])

    async def test_upload_transport_blocks_are_not_transcription_boundaries(self):
        block = b"\x01\x00" * (16 * 16000)
        tail = b"\x02\x00" * 16000
        ws = FakeWebSocket([
            control("config", tts_enabled=False), control("audio_start"),
            audio(block), audio(tail), control("audio_end"),
        ])
        with patch("main.transcribe_pcm16", return_value=(
            [("Der lange Satz endet hier.", 17.0), (" Kein Ende", 17.0)], "de",
        )) as stt, patch("main.translate_text", return_value="Übersetzung"):
            await ws_translate(ws)

        stt.assert_called_once_with(block + tail, "de", "small", context=STT_CONTEXT_DEFAULT)
        self.assertEqual([msg["text"] for msg in ws.sent if msg["type"] == "transcript"], [
            "Der lange Satz endet hier.",
        ])

    async def test_server_meter_and_next_sentence_during_slow_tts(self):
        ws = InteractiveWebSocket()
        ws.incoming.put_nowait(control("config", input_mode="server", output_mode="server"))
        ws.incoming.put_nowait(control("server_audio_start"))
        started = asyncio.Event()
        release_tts = threading.Event()

        def synthesize(text, voice_id):
            if text == "Erster Satz.":
                release_tts.wait()
            return b"wav", 16000, voice_id

        with (
            patch("main.ServerAudioCapture") as capture,
            patch("main.server_player") as player,
            patch("main.time", wraps=time) as clock,
            patch("main.transcribe_pcm16", side_effect=[
                ([("Erster Satz.", 0.04)], "de"),
                ([("Zweiter Satz.", 0.12)], "de"),
                ([("Dritter Satz.", 0.04)], "de"),
            ]),
            patch("main.translate_text", side_effect=lambda text, *_, **__: text),
            patch("main.synthesize_wav", side_effect=synthesize),
        ):
            player.is_playing = False
            capture.return_value.start.side_effect = started.set
            task = asyncio.create_task(ws_translate(ws))
            try:
                await asyncio.wait_for(started.wait(), 2)
                on_block = capture.call_args.args[2]

                async def feed(at, level):
                    clock.monotonic.return_value = at
                    await asyncio.to_thread(on_block, np.full(640, level, dtype=np.float32))

                await feed(1.0, 0.05)
                await feed(2.0, 0)
                await ws.wait_for(type="status", state="tts")

                # A second utterance starts and ends while the first TTS call is blocked.
                await feed(3.0, 0.1)
                await ws.wait_for(type="server_mic_level", pct=50)
                await feed(4.0, 0)
                await ws.wait_for(type="server_mic_level", vad_state="Satzende wird geprüft…", pct=0)
                release_tts.set()
                await ws.wait_for(type="transcript", text="Zweiter Satz.")
                await ws.wait_for(type="status", state="idle")

                player.is_playing = True
                await feed(5.0, 0.12)
                await ws.wait_for(type="server_mic_level", pct=60, vad_state="Pausiert (Ausgabe läuft)")
                player.is_playing = False
                await feed(6.0, 0.15)
                await ws.wait_for(type="server_mic_level", pct=75, vad_state="Sprache erkannt…")

                ws.incoming.put_nowait(control("server_audio_stop"))
                await ws.wait_for(type="transcript", text="Dritter Satz.")
                await ws.wait_for(type="status", state="idle")
                self.assertEqual(player.enqueue.call_count, 3)
                capture.return_value.stop.assert_called_once()
            finally:
                release_tts.set()
                ws.incoming.put_nowait({"type": "websocket.disconnect"})
                await asyncio.wait_for(task, 2)
