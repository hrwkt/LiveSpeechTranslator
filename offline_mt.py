"""Optionale Offline-Übersetzung mit vorhandenen Argos-Sprachpaketen."""

import asyncio

from pipeline import TranslationResult
from translate import TranslationError


class OfflineTranslationProvider:
    async def translate(self, text, *, source_lang, target_lang, context):
        def run():
            try:
                from argostranslate.translate import get_installed_languages
            except ImportError:
                raise TranslationError("Offline-MT benötigt Argos Translate und lokale Sprachpakete.") from None
            langs = {lang.code: lang for lang in get_installed_languages()}
            translator = (langs[source_lang].get_translation(langs[target_lang])
                          if source_lang in langs and target_lang in langs else None)
            if translator is None:
                raise TranslationError(f"Kein lokales Argos-Sprachpaket für {source_lang} → {target_lang}.")
            return TranslationResult(model_name=f"Argos Translate/{source_lang}-{target_lang}",
                                     translated_text=translator.translate(text))

        try:
            return await asyncio.to_thread(run)
        except TranslationError:
            raise
        except Exception:
            raise TranslationError(f"Lokale Argos-Übersetzung für {target_lang} fehlgeschlagen.") from None