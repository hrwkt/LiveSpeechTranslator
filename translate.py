"""Schnelle Übersetzung mit Google GTX und MyMemory-Fallback."""

import requests
from deep_translator import MyMemoryTranslator

from languages import LANGUAGES

_SESSION = requests.Session()


def translate_text(text: str, source_lang: str = "de", target_lang: str = "ru") -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    if source_lang != "auto" and source_lang == target_lang:
        return cleaned

    sl = "auto" if source_lang == "auto" else LANGUAGES.get(source_lang, {}).get("translate", source_lang)
    tl = LANGUAGES.get(target_lang, {}).get("translate", target_lang)

    # 1. Primär: Google GTX-Endpoint (geringe Latenz ~100-250ms, kein HTML-Scraping)
    try:
        resp = _SESSION.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": cleaned},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data and isinstance(data[0], list):
                translated = "".join(part[0] for part in data[0] if part and part[0])
                if translated.strip():
                    return translated.strip()
    except Exception as exc:
        print(f"[Translate] GTX-Fehler, nutze Fallback: {exc}")

    # 2. Fallback: MyMemoryTranslator (benötigt konkrete Quellsprache)
    mm_source = LANGUAGES.get(source_lang, {}).get("mymemory") if source_lang != "auto" else "en-US"
    mm_target = LANGUAGES.get(target_lang, {}).get("mymemory", tl)
    if mm_source and mm_target:
        try:
            translator = MyMemoryTranslator(source=mm_source, target=mm_target)
            res = translator.translate(cleaned)
            if res:
                return res.strip()
        except Exception as exc:
            print(f"[Translate] MyMemory-Fehler: {exc}")

    raise RuntimeError("Übersetzung fehlgeschlagen (alle Backends nicht erreichbar).")
