import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from starlette.datastructures import Address, URL

from main import app, ws_translate
from settings import SettingsStore
from testing.test_sentence_translation import FakeWebSocket, audio, control


async def http_request(path, payload=None, *, scheme="https", host="translator.test", client="192.0.2.5"):
    incoming = json.dumps(payload).encode() if payload is not None else b""
    messages = []

    async def receive():
        return {"type": "http.request", "body": incoming}

    async def send(message):
        messages.append(message)

    await app({
        "type": "http", "method": "GET" if payload is None else "POST",
        "path": path, "scheme": scheme, "query_string": b"", "client": (client, 1234),
        "headers": [(b"host", host.encode()), (b"content-type", b"application/json")],
    }, receive, send)
    return messages[0]["status"], b"".join(msg.get("body", b"") for msg in messages[1:])


KEY = "test-browser-only-key"


class TranslationApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.settings_directory = tempfile.TemporaryDirectory()
        settings = SettingsStore(Path(self.settings_directory.name) / "settings.json")
        self.settings_patch = patch("main.settings_store", settings)
        self.settings_patch.start()

    def tearDown(self):
        self.settings_patch.stop()
        self.settings_directory.cleanup()

    async def test_config_offers_only_english_and_russian_and_no_credentials(self):
        with patch("main.list_audio_devices", return_value={}), patch.dict("os.environ", {"DEEPL_API_KEY": KEY}):
            status, body = await http_request("/api/config")
        self.assertEqual(status, 200)
        cfg = json.loads(body)
        self.assertEqual({lang["code"] for lang in cfg["target_languages"]}, {"en", "ru"})
        self.assertEqual({voice["lang"] for voice in cfg["voices"]}, {"en", "ru"})
        self.assertEqual(cfg["defaults"]["model_size"], "small")
        self.assertNotIn(b"api_key", body)
        self.assertNotIn(KEY.encode(), body)

    async def test_text_routes_key_to_selected_provider_without_echo(self):
        with patch("main.translate_text", return_value="In the beginning.") as translate:
            status, body = await http_request("/api/translate-text", {
                "text": "Am Anfang.", "target_lang": "en", "tts_enabled": False,
                "translation": {"provider": "deepl", "api_key": KEY},
            })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["provider"], "deepl")
        self.assertEqual(translate.call_args.kwargs["options"].api_key.get_secret_value(), KEY)
        self.assertNotIn(KEY.encode(), body)

    async def test_tts_failure_does_not_hide_translated_text(self):
        with (
            patch("main.translate_text", return_value="Translation remains visible"),
            patch("main.synthesize_wav", side_effect=RuntimeError("no voice")),
        ):
            status, body = await http_request("/api/translate-text", {
                "text": "Hallo", "target_lang": "en", "tts_enabled": True,
            })
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(data["translated_text"], "Translation remains visible")
        self.assertEqual(data["tts_error"], "no voice")
        self.assertIsNone(data["audio_wav_base64"])

    async def test_http_allows_loopback_but_rejects_remote_keys(self):
        payload = {"text": "Hallo", "translation": {"provider": "llm", "api_key": KEY}, "tts_enabled": False}
        with patch("main.translate_text", return_value="Привет") as translate:
            status, body = await http_request("/api/translate-text", payload, scheme="http")
            self.assertEqual(status, 400)
            self.assertNotIn(KEY.encode(), body)
            status, _ = await http_request("/api/translate-text", payload, scheme="http", host="localhost", client="127.0.0.1")
            self.assertEqual(status, 200)
        translate.assert_called_once()

    async def test_invalid_requests_do_not_echo_keys_in_validation_errors(self):
        with patch("main.translate_text") as translate:
            for invalid in ({"source_lang": "auto"}, {"target_lang": "fr"}, {"text": None}):
                with self.subTest(invalid=invalid):
                    status, body = await http_request("/api/translate-text", {
                        "text": "Hallo", "translation": {"provider": "llm", "api_key": KEY}, **invalid,
                    })
                    self.assertEqual(status, 422)
                    self.assertNotIn(KEY.encode(), body)
            status, body = await http_request("/api/translate-text", {
                "text": "Hallo", "translation": {"provider": "llm", "api_key": {"input": KEY}},
            })
            self.assertEqual(status, 422)
            self.assertNotIn(KEY.encode(), body)
        translate.assert_not_called()

    async def test_websocket_settings_become_defaults_for_other_browsers(self):
        ws = FakeWebSocket([control(
            "config", target_lang="en", voice_id="piper:en_US-lessac-medium",
            model_size="base", stt_context="Psalmen", tts_speed=1.1,
            vad_threshold=25, silence_ms=900,
        )])
        await ws_translate(ws)

        with patch("main.list_audio_devices", return_value={}):
            status, body = await http_request("/api/config")
        self.assertEqual(status, 200)
        defaults = json.loads(body)["defaults"]
        self.assertEqual(defaults["target_lang"], "en")
        self.assertEqual(defaults["voice_id"], "piper:en_US-lessac-medium")
        self.assertEqual(defaults["model_size"], "base")
        self.assertEqual(defaults["stt_context"], "Psalmen")
        self.assertEqual(defaults["tts_speed"], 1.1)
        self.assertEqual(defaults["vad_threshold"], 25)
        self.assertEqual(defaults["silence_ms"], 900)

    async def test_websocket_settings_are_used_but_never_echo_key(self):
        ws = FakeWebSocket([
            control("config", target_lang="en", tts_enabled=False, stt_context="Psalmen",
                    translation={"provider": "llm", "api_key": KEY}),
            control("audio_start"), audio(b"\x00\x00" * 32000), control("audio_end"),
            control("config", translation={"provider": "llm"}),
            control("audio_start"), audio(b"\x00\x00" * 32000), control("audio_end"),
        ])
        ws.url = URL("wss://translator.test/ws/translate")
        with patch("main.transcribe_pcm16", return_value=([
            ("Wir lesen Psalm 23.", 1), (" Der Herr ist mein Hirte.", 2),
        ], "de")) as stt, patch("main.translate_text", return_value="Translation.") as translate:
            await ws_translate(ws)
        self.assertEqual(stt.call_args.kwargs["context"], "Psalmen")
        calls = [call.kwargs for call in translate.call_args_list]
        self.assertEqual([call["preceding_text"] for call in calls], ["", "Wir lesen Psalm 23."] * 2)
        self.assertEqual(calls[0]["options"].api_key.get_secret_value(), KEY)
        self.assertIsNone(calls[2]["options"].api_key)
        self.assertEqual([msg["provider"] for msg in ws.sent if msg["type"] == "translation"], ["llm"] * 4)
        self.assertNotIn(KEY, json.dumps(ws.sent))
        self.assertNotIn("api_key", json.dumps(ws.sent))

    async def test_websocket_rejects_remote_plaintext_key_and_unsupported_languages(self):
        ws = FakeWebSocket([
            control("config", target_lang="fr"),
            control("config", translation={"provider": "deepl", "api_key": KEY}),
        ])
        ws.url = URL("ws://translator.test/ws/translate")
        ws.client = Address("192.0.2.5", 1234)
        await ws_translate(ws)
        self.assertEqual([msg["type"] for msg in ws.sent], ["error", "error"])
        self.assertIn("Nur Deutsch", ws.sent[0]["message"])
        self.assertIn("HTTPS", ws.sent[1]["message"])
        self.assertNotIn(KEY, json.dumps(ws.sent))
