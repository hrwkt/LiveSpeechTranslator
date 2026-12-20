import json
from pathlib import Path
import tempfile
import unittest

from settings import AppSettings, SettingsStore
from translate import TranslationOptions


class SettingsStoreTest(unittest.TestCase):
    def test_settings_survive_reload_without_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            settings = AppSettings(
                target_lang="en",
                voice_id="piper:en_US-lessac-medium",
                model_size="base",
                stt_context="Korinther",
                translation=TranslationOptions(
                    provider="llm", llm_model="test-model", api_key="not-persistent",
                ),
                tts_enabled=False,
                input_mode="server",
                input_device="mic-1",
                input_channel=2,
                output_device="speakers-1",
                output_channel=1,
                tts_speed=1.1,
                echo_mute=False,
                vad_threshold=25,
                silence_ms=900,
            )

            store.save(settings)
            reloaded = SettingsStore(path).get()

            self.assertEqual(reloaded.target_lang, "en")
            self.assertEqual(reloaded.model_size, "base")
            self.assertEqual(reloaded.translation.llm_model, "test-model")
            self.assertEqual(reloaded.input_device, "mic-1")
            self.assertEqual(reloaded.input_channel, 2)
            self.assertEqual(reloaded.tts_speed, 1.1)
            self.assertFalse(reloaded.tts_enabled)
            self.assertIsNone(reloaded.translation.api_key)
            self.assertIsNone(store.get().translation.api_key)
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("not-persistent", raw)
            self.assertNotIn("api_key", raw)

    def test_missing_or_invalid_file_uses_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            self.assertEqual(SettingsStore(path).get(), AppSettings())

            path.write_text(json.dumps({"model_size": "unknown"}), encoding="utf-8")
            self.assertEqual(SettingsStore(path).get(), AppSettings())


if __name__ == "__main__":
    unittest.main()
