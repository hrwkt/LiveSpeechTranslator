import json
import os
import unittest
from unittest.mock import Mock, patch

import requests
from pydantic import SecretStr, ValidationError

from translate import (
    DEFAULT_TRANSLATION_CONTEXT,
    MAX_TRANSLATION_CONTEXT_CHARS,
    TranslationOptions,
    translate_text,
)


class TranslationOptionsTests(unittest.TestCase):
    def test_defaults_and_secret_exclusion(self):
        options = TranslationOptions(api_key="test-secret")
        self.assertEqual(options.provider, "google")
        self.assertEqual(options.context, DEFAULT_TRANSLATION_CONTEXT)
        self.assertEqual(options.llm_model, "")
        self.assertEqual(options.deepl_formality, "default")
        self.assertEqual(options.api_key, SecretStr("test-secret"))
        self.assertNotIn("api_key", options.model_dump())
        self.assertNotIn("api_key", options.model_dump_json())
        self.assertNotIn("test-secret", repr(options))

    def test_invalid_options_and_length_limits(self):
        for field, value in (
            ("provider", "other"),
            ("deepl_formality", "more"),
            ("context", "x" * (MAX_TRANSLATION_CONTEXT_CHARS + 1)),
            ("llm_model", "x" * 151),
            ("api_key", "test-secret" * 50),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError) as error:
                TranslationOptions(**{field: value})
            self.assertNotIn("test-secret", str(error.exception))


class TranslationBackendTests(unittest.TestCase):
    def setUp(self):
        self.env = self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.request = self.enterContext(patch("translate._SESSION.request"))

    def respond(self, data, status=200):
        response = Mock(spec=requests.Response)
        response.status_code = status
        response.json.return_value = data
        self.request.return_value = response
        return response

    def test_empty_input_and_invalid_languages_do_not_make_requests(self):
        self.assertEqual(translate_text("  \n"), "")
        for source, target in [("auto", "en"), ("fr", "ru"), ("de", "de"), ("de", "uk")]:
            with self.subTest(source=source, target=target):
                with self.assertRaisesRegex(RuntimeError, "Deutsch nach Russisch oder Englisch"):
                    translate_text("Hallo", source, target)
        self.request.assert_not_called()

    def test_google_default_ignores_other_provider_keys_and_context(self):
        self.env.update(DEEPL_API_KEY="test-free:fx", LLM_API_KEY="test-llm")
        self.respond([[["Привет", "Hallo"], ["!", "!"]]])
        self.assertEqual(translate_text("  Hallo! ", preceding_text="Voriger Satz."), "Привет!")
        self.request.assert_called_once_with(
            "GET", "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "de", "tl": "ru", "dt": "t", "q": "Hallo!"},
            timeout=5, allow_redirects=False,
        )

    def test_google_target_english(self):
        self.respond([[["Hello", "Hallo"]]])
        self.assertEqual(translate_text("Hallo", target_lang="en"), "Hello")
        self.assertEqual(self.request.call_args.kwargs["params"]["tl"], "en")

    def test_deepl_browser_key_overrides_server_and_free_host_is_selected(self):
        self.env["DEEPL_API_KEY"] = "test-server-pro"
        self.respond({"translations": [{"text": "  Привет! "}]})
        options = TranslationOptions(
            provider="deepl", api_key="test-browser:fx", context=" Predigt ", deepl_formality="prefer_more",
        )
        self.assertEqual(translate_text(" Hallo! ", options=options, preceding_text=" Zuvor. "), "Привет!")
        self.request.assert_called_once_with(
            "POST", "https://api-free.deepl.com/v2/translate", timeout=15, allow_redirects=False,
            headers={"Authorization": "DeepL-Auth-Key test-browser:fx"},
            json={
                "text": ["Hallo!"], "source_lang": "DE", "target_lang": "RU",
                "model_type": "prefer_quality_optimized", "formality": "prefer_more", "context": "Predigt\n\nZuvor.",
            },
        )

    def test_deepl_uses_server_key_and_omits_empty_context(self):
        self.env["DEEPL_API_KEY"] = "test-server-pro"
        self.respond({"translations": [{"text": "Hello!"}]})
        options = TranslationOptions(provider="deepl", context="")
        self.assertEqual(translate_text("Hallo!", target_lang="en", options=options), "Hello!")
        request = self.request.call_args
        self.assertEqual(request.args, ("POST", "https://api.deepl.com/v2/translate"))
        self.assertEqual(request.kwargs["headers"], {"Authorization": "DeepL-Auth-Key test-server-pro"})
        self.assertEqual(request.kwargs["json"]["target_lang"], "EN-US")
        self.assertNotIn("context", request.kwargs["json"])

    def test_llm_default_host_and_model_use_server_key(self):
        self.env["LLM_API_KEY"] = "test-server-llm"
        self.respond({"choices": [{"message": {"content": " Привет. "}, "finish_reason": "stop"}]})
        self.assertEqual(translate_text("Hallo.", options=TranslationOptions(provider="llm")), "Привет.")
        request = self.request.call_args
        self.assertEqual(request.args, ("POST", "https://api.openai.com/v1/chat/completions"))
        self.assertEqual(request.kwargs["headers"], {"Authorization": "Bearer test-server-llm"})
        self.assertEqual(request.kwargs["json"]["model"], "gpt-4o-mini")
        self.assertFalse(request.kwargs["allow_redirects"])
        self.assertEqual(request.kwargs["timeout"], 30)

    def test_llm_browser_key_and_model_override_server_and_context_stays_separate(self):
        self.env.update(LLM_API_KEY="test-server-llm", LLM_MODEL="server-model")
        self.respond({"choices": [{"message": {"content": "See John 3:16."}}]})
        options = TranslationOptions(
            provider="llm", api_key="test-browser-llm", llm_model="browser-model", context="Bibelstudium",
        )
        self.assertEqual(
            translate_text(" Siehe Johannes 3:16. ", target_lang="en", options=options, preceding_text=" Zuvor. "),
            "See John 3:16.",
        )
        request = self.request.call_args
        self.assertEqual(request.kwargs["headers"], {"Authorization": "Bearer test-browser-llm"})
        self.assertEqual(request.kwargs["json"]["model"], "browser-model")
        system, user = request.kwargs["json"]["messages"]
        self.assertEqual(system["role"], "system")
        self.assertIn("German into English", system["content"])
        self.assertIn("Bible citations", system["content"])
        self.assertEqual(user["role"], "user")
        self.assertEqual(json.loads(user["content"]), {
            "context": "Bibelstudium", "preceding_text": "Zuvor.", "text": "Siehe Johannes 3:16.",
        })

    def test_llm_custom_base_url_needs_no_key(self):
        self.env.update(LLM_BASE_URL="http://127.0.0.1:11434/v1/", LLM_MODEL="local-model")
        self.respond({"choices": [{"message": {"content": "Привет!"}}]})
        self.assertEqual(translate_text("Hallo!", options=TranslationOptions(provider="llm")), "Привет!")
        request = self.request.call_args
        self.assertEqual(request.args, ("POST", "http://127.0.0.1:11434/v1/chat/completions"))
        self.assertNotIn("Authorization", request.kwargs["headers"])
        self.assertEqual(request.kwargs["json"]["model"], "local-model")

    def test_missing_keys_and_invalid_llm_base_are_actionable(self):
        for provider, env_var in [("deepl", "DEEPL_API_KEY"), ("llm", "LLM_API_KEY")]:
            with self.subTest(provider=provider), self.assertRaisesRegex(RuntimeError, env_var):
                translate_text("Hallo", options=TranslationOptions(provider=provider))
        self.env["LLM_BASE_URL"] = "https://user:test-secret@example.invalid/v1"
        with self.assertRaisesRegex(RuntimeError, "LLM_BASE_URL") as error:
            translate_text("Hallo", options=TranslationOptions(provider="llm"))
        self.assertNotIn("test-secret", str(error.exception))
        self.request.assert_not_called()

    def test_http_failures_are_sanitized_and_do_not_fall_back(self):
        options = TranslationOptions(provider="deepl", api_key="test-private-key:fx")
        for status, hint in [(302, "Weiterleitung"), (403, "API-Schlüssel"), (429, "Anfragenlimit"), (456, "Kontingent")]:
            with self.subTest(status=status):
                self.request.reset_mock()
                response = self.respond({"error": "test-private-key:fx private-response"}, status=status)
                with self.assertRaisesRegex(RuntimeError, hint) as error:
                    translate_text("Hallo", options=options)
                self.assertNotIn("test-private-key", str(error.exception))
                self.assertNotIn("private-response", str(error.exception))
                self.request.assert_called_once()
                self.assertFalse(self.request.call_args.kwargs["allow_redirects"])
                response.json.assert_not_called()

    def test_network_errors_and_invalid_json_are_sanitized(self):
        for failure, hint in [(requests.Timeout, "Zeitlimit"), (requests.ConnectionError, "Netzwerkverbindung")]:
            with self.subTest(failure=failure):
                self.request.reset_mock()
                self.request.side_effect = failure("private-network-error")
                with self.assertRaisesRegex(RuntimeError, hint) as error:
                    translate_text("Hallo")
                self.assertNotIn("private-network-error", str(error.exception))
                self.request.assert_called_once()
        self.request.side_effect = None
        self.respond(None).json.side_effect = ValueError("private-response")
        with self.assertRaisesRegex(RuntimeError, "Ungültige API-Antwort") as error:
            translate_text("Hallo")
        self.assertNotIn("private-response", str(error.exception))

    def test_empty_translations_and_incomplete_llm_output_are_rejected(self):
        for options, response in [
            (TranslationOptions(), [[[None]]]),
            (TranslationOptions(provider="deepl", api_key="test-deepl"), {"translations": []}),
            (TranslationOptions(provider="llm", api_key="test-llm"), {
                "choices": [{"message": {"content": "Unfertig"}, "finish_reason": "length"}],
            }),
        ]:
            with self.subTest(provider=options.provider):
                self.respond(response)
                with self.assertRaisesRegex(RuntimeError, "Keine gültige Übersetzung"):
                    translate_text("Hallo", options=options)
