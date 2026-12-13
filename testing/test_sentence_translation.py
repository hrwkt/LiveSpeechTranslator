import json
import unittest
from unittest.mock import patch

from main import ws_translate
from sentences import completed_sentences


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
        ]) as stt, patch("main.translate_text", side_effect=lambda text, *_: text):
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

        stt.assert_called_once_with(block + tail, "de", "tiny")
        self.assertEqual([msg["text"] for msg in ws.sent if msg["type"] == "transcript"], [
            "Der lange Satz endet hier.",
        ])
