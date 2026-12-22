import unittest
from types import SimpleNamespace
from unittest.mock import call, patch, sentinel

import stt
from sentences import completed_sentences


class WhisperTests(unittest.TestCase):
    PCM = b"\x00\x20" * 3200

    def test_small_default_and_turbo_are_cached_cpu_models(self):
        with patch("stt._MODELS", {}), patch("stt.WhisperModel") as load:
            load.side_effect = [sentinel.small, sentinel.turbo]
            self.assertIs(stt.get_whisper_model(), sentinel.small)
            self.assertIs(stt.get_whisper_model("unbekannt"), sentinel.small)
            self.assertIs(stt.get_whisper_model("large-v3-turbo"), sentinel.turbo)
            self.assertIs(stt.get_whisper_model("large-v3-turbo"), sentinel.turbo)

        options = {"device": "cpu", "compute_type": "int8", "cpu_threads": stt.CPU_THREADS}
        self.assertEqual(load.call_args_list, [call("small", **options), call("large-v3-turbo", **options)])

    def test_german_beam_search_and_hotwords_preserve_word_times(self):
        with patch("stt.get_whisper_model") as get_model:
            model = get_model.return_value
            model.transcribe.return_value = (iter([
                SimpleNamespace(no_speech_prob=0.1, avg_logprob=-0.3, words=[
                    SimpleNamespace(word="Wir", end=0.1),
                    SimpleNamespace(word=" lesen.", end=0.19),
                ]),
                SimpleNamespace(no_speech_prob=0.9, avg_logprob=-1.1, words=[
                    SimpleNamespace(word=" Nicht gesprochen.", end=0.2),
                ]),
            ]), SimpleNamespace(language="en"))
            result = stt.transcribe_pcm16(self.PCM, "auto")

        self.assertEqual(result, ([("Wir", 0.1), (" lesen.", 0.19)], "de"))
        get_model.assert_called_once_with("small")
        options = model.transcribe.call_args.kwargs
        self.assertEqual(options["language"], "de")
        self.assertGreater(options["beam_size"], 1)
        self.assertTrue(options["word_timestamps"])
        self.assertEqual(options["hotwords"], stt.STT_CONTEXT_DEFAULT)
        self.assertIn("Korinther", options["hotwords"])
        self.assertIsNone(options.get("initial_prompt"))
        self.assertIsNone(options.get("prefix"))

    def test_context_can_be_replaced_disabled_and_clipped(self):
        for context, hotwords in (
            ("  Gethsemane, 1. Korinther  ", "Gethsemane, 1. Korinther"),
            (" \t\n ", None),
            ("Ä" * (stt.MAX_STT_CONTEXT_CHARS + 10), "Ä" * stt.MAX_STT_CONTEXT_CHARS),
        ):
            with self.subTest(hotwords=hotwords), patch("stt.get_whisper_model") as get_model:
                model = get_model.return_value
                model.transcribe.return_value = ([], None)
                stt.transcribe_pcm16(self.PCM, "en", "large-v3-turbo", context=context)
                get_model.assert_called_once_with("large-v3-turbo")
                self.assertEqual(model.transcribe.call_args.kwargs["language"], "de")
                self.assertEqual(model.transcribe.call_args.kwargs["hotwords"], hotwords)

    def test_sermon_terms_come_first_and_glossary_terms_are_not_cut_off(self):
        prompt = stt.build_stt_prompt(
            ["Offenbarung", "x" * stt.MAX_STT_CONTEXT_CHARS, "Heiliger Geist"],
            priority=" offenbarung ,  Rut  ",
        )
        self.assertEqual(prompt, "offenbarung, Rut, Heiliger Geist")

    def test_short_or_silent_audio_does_not_load_a_model(self):
        with patch("stt.get_whisper_model") as get_model:
            self.assertEqual(stt.transcribe_pcm16(self.PCM[:100]), ([], ""))
            self.assertEqual(stt.transcribe_pcm16(bytes(len(self.PCM))), ([], ""))
            get_model.assert_not_called()


class BibleSentenceTests(unittest.TestCase):
    def test_numbered_books_do_not_end_a_sentence(self):
        for book in ("1. Kor.", "2. Korintherbrief", "2. Könige", "3. Mose", "II. Tim.", "1. Buch Samuel"):
            with self.subTest(book=book):
                first = f"Wir lesen {book} 3,5."
                words = [("Wir lesen", 0.8)]
                words.extend((f" {part}", 1.0 + i) for i, part in enumerate(book.split()))
                words.extend([(" 3,5", 4.4), (".", 4.5), (" Danach", 5.0)])
                self.assertEqual(completed_sentences(words, allow_final=False), [(first, 4.5)])

    def test_pause_does_not_complete_a_partial_reference(self):
        for pending in (" Wir lesen aus dem 1.", " 2.", " Siehe 1. Joh.", " „Vgl. Kap.“"):
            with self.subTest(pending=pending):
                words = [("Es beginnt.", 0.8), (pending, 2.0), ("  ", 2.4)]
                self.assertEqual(completed_sentences(words, allow_final=True), [("Es beginnt.", 0.8)])

    def test_abbreviations_and_closing_quotes_keep_punctuation_timestamps(self):
        words = [("Vgl.", 0.15), (" z.", 0.25), (" B.", 0.35), (" Kap.", 0.45),
                 (" 3.3", 0.65), (".", 0.7), (" „Wirklich?", 1.4), ("“", 1.5)]
        self.assertEqual(completed_sentences(words, allow_final=False), [("Vgl. z. B. Kap. 3.3.", 0.7)])
        self.assertEqual(completed_sentences(words, allow_final=True), [
            ("Vgl. z. B. Kap. 3.3.", 0.7), ("„Wirklich?“", 1.5),
        ])

    def test_pause_does_not_complete_open_text_or_punctuation_only(self):
        for fragment in (" Weiter in 2. Mose", " Dann folgt:", " Äh...", "?!"):
            with self.subTest(fragment=fragment):
                self.assertEqual(completed_sentences([(fragment, 1.0)], allow_final=True), [])

    def test_numeric_sentence_end_is_still_allowed(self):
        words = [("Wir lesen Psalm 3.", 1.0), (" Nun sind wir zu 2.", 2.0)]
        self.assertEqual(completed_sentences(words, allow_final=True), [
            ("Wir lesen Psalm 3.", 1.0), ("Nun sind wir zu 2.", 2.0),
        ])


if __name__ == "__main__":
    unittest.main()
