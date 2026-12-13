"""Sprach- und Stimmenkonfiguration für STT, Übersetzung und TTS."""

LANGUAGES = {
    "de": {
        "name": "Deutsch",
        "whisper": "de",
        "translate": "de",
        "mymemory": "de-DE",
    },
    "ru": {
        "name": "Russisch (Русский)",
        "whisper": "ru",
        "translate": "ru",
        "mymemory": "ru-RU",
    },
    "en": {
        "name": "Englisch (English)",
        "whisper": "en",
        "translate": "en",
        "mymemory": "en-US",
    },
    "uk": {
        "name": "Ukrainisch (Українська)",
        "whisper": "uk",
        "translate": "uk",
        "mymemory": "uk-UA",
    },
    "fr": {
        "name": "Französisch (Français)",
        "whisper": "fr",
        "translate": "fr",
        "mymemory": "fr-FR",
    },
    "es": {
        "name": "Spanisch (Español)",
        "whisper": "es",
        "translate": "es",
        "mymemory": "es-ES",
    },
    "it": {
        "name": "Italienisch (Italiano)",
        "whisper": "it",
        "translate": "it",
        "mymemory": "it-IT",
    },
    "pl": {
        "name": "Polnisch (Polski)",
        "whisper": "pl",
        "translate": "pl",
        "mymemory": "pl-PL",
    },
    "tr": {
        "name": "Türkisch (Türkçe)",
        "whisper": "tr",
        "translate": "tr",
        "mymemory": "tr-TR",
    },
    "nl": {
        "name": "Niederländisch (Nederlands)",
        "whisper": "nl",
        "translate": "nl",
        "mymemory": "nl-NL",
    },
    "pt": {
        "name": "Portugiesisch (Português)",
        "whisper": "pt",
        "translate": "pt",
        "mymemory": "pt-BR",
    },
    "zh": {
        "name": "Chinesisch (中文)",
        "whisper": "zh",
        "translate": "zh-CN",
        "mymemory": "zh-CN",
    },
}

PIPER_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"

# Verifizierte Piper- und Silero-Stimmen je Zielsprache
VOICES = [
    # Russisch
    {
        "id": "silero:ru:v5_ru:xenia",
        "lang": "ru",
        "engine": "silero",
        "label": "Xenia (Silero v5, weiblich, 48kHz)",
        "model_id": "v5_ru",
        "speaker": "xenia",
        "sample_rate": 48000,
    },
    {
        "id": "silero:ru:v5_ru:aidar",
        "lang": "ru",
        "engine": "silero",
        "label": "Aidar (Silero v5, männlich, 48kHz)",
        "model_id": "v5_ru",
        "speaker": "aidar",
        "sample_rate": 48000,
    },
    {
        "id": "silero:ru:v5_ru:baya",
        "lang": "ru",
        "engine": "silero",
        "label": "Baya (Silero v5, weiblich, 48kHz)",
        "model_id": "v5_ru",
        "speaker": "baya",
        "sample_rate": 48000,
    },
    {
        "id": "silero:ru:v5_ru:eugene",
        "lang": "ru",
        "engine": "silero",
        "label": "Eugene (Silero v5, männlich, 48kHz)",
        "model_id": "v5_ru",
        "speaker": "eugene",
        "sample_rate": 48000,
    },
    {
        "id": "piper:ru_RU-irina-medium",
        "lang": "ru",
        "engine": "piper",
        "label": "Irina (Piper, weiblich, leichtgewichtig)",
        "path": "ru/ru_RU/irina/medium/ru_RU-irina-medium",
    },
    {
        "id": "piper:ru_RU-dmitri-medium",
        "lang": "ru",
        "engine": "piper",
        "label": "Dmitri (Piper, männlich, leichtgewichtig)",
        "path": "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium",
    },
    {
        "id": "piper:ru_RU-denis-medium",
        "lang": "ru",
        "engine": "piper",
        "label": "Denis (Piper, männlich, leichtgewichtig)",
        "path": "ru/ru_RU/denis/medium/ru_RU-denis-medium",
    },
    {
        "id": "piper:ru_RU-ruslan-medium",
        "lang": "ru",
        "engine": "piper",
        "label": "Ruslan (Piper, männlich, leichtgewichtig)",
        "path": "ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium",
    },
    # Deutsch
    {
        "id": "piper:de_DE-thorsten-medium",
        "lang": "de",
        "engine": "piper",
        "label": "Thorsten (Piper, männlich, medium)",
        "path": "de/de_DE/thorsten/medium/de_DE-thorsten-medium",
    },
    {
        "id": "piper:de_DE-kerstin-medium",
        "lang": "de",
        "engine": "piper",
        "label": "Kerstin (Piper, weiblich, medium)",
        "path": "de/de_DE/kerstin/medium/de_DE-kerstin-medium",
    },
    {
        "id": "piper:de_DE-thorsten-high",
        "lang": "de",
        "engine": "piper",
        "label": "Thorsten High (Piper, männlich, high)",
        "path": "de/de_DE/thorsten/high/de_DE-thorsten-high",
    },
    {
        "id": "silero:de:v3_de:eva_k",
        "lang": "de",
        "engine": "silero",
        "label": "Eva K (Silero v3, weiblich, 48kHz)",
        "model_id": "v3_de",
        "speaker": "eva_k",
        "sample_rate": 48000,
    },
    # Englisch
    {
        "id": "piper:en_US-lessac-medium",
        "lang": "en",
        "engine": "piper",
        "label": "Lessac (Piper US, weiblich)",
        "path": "en/en_US/lessac/medium/en_US-lessac-medium",
    },
    {
        "id": "piper:en_US-ryan-medium",
        "lang": "en",
        "engine": "piper",
        "label": "Ryan (Piper US, männlich)",
        "path": "en/en_US/ryan/medium/en_US-ryan-medium",
    },
    {
        "id": "piper:en_GB-jenny_dioco-medium",
        "lang": "en",
        "engine": "piper",
        "label": "Jenny (Piper UK, weiblich)",
        "path": "en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium",
    },
    # Ukrainisch
    {
        "id": "piper:uk_UA-tetiana-high",
        "lang": "uk",
        "engine": "piper",
        "label": "Tetiana (Piper, weiblich, high)",
        "path": "uk/uk_UA/tetiana/high/uk_UA-tetiana-high",
    },
    {
        "id": "piper:uk_UA-mykyta-high",
        "lang": "uk",
        "engine": "piper",
        "label": "Mykyta (Piper, männlich, high)",
        "path": "uk/uk_UA/mykyta/high/uk_UA-mykyta-high",
    },
    # Französisch
    {
        "id": "piper:fr_FR-siwis-medium",
        "lang": "fr",
        "engine": "piper",
        "label": "Siwis (Piper, weiblich)",
        "path": "fr/fr_FR/siwis/medium/fr_FR-siwis-medium",
    },
    {
        "id": "piper:fr_FR-tom-medium",
        "lang": "fr",
        "engine": "piper",
        "label": "Tom (Piper, männlich)",
        "path": "fr/fr_FR/tom/medium/fr_FR-tom-medium",
    },
    # Spanisch
    {
        "id": "piper:es_ES-davefx-medium",
        "lang": "es",
        "engine": "piper",
        "label": "Davefx (Piper, männlich)",
        "path": "es/es_ES/davefx/medium/es_ES-davefx-medium",
    },
    {
        "id": "piper:es_ES-sharvard-medium",
        "lang": "es",
        "engine": "piper",
        "label": "Sharvard (Piper, weiblich/männlich)",
        "path": "es/es_ES/sharvard/medium/es_ES-sharvard-medium",
    },
    # Italienisch
    {
        "id": "piper:it_IT-paola-medium",
        "lang": "it",
        "engine": "piper",
        "label": "Paola (Piper, weiblich)",
        "path": "it/it_IT/paola/medium/it_IT-paola-medium",
    },
    # Polnisch
    {
        "id": "piper:pl_PL-gosia-medium",
        "lang": "pl",
        "engine": "piper",
        "label": "Gosia (Piper, weiblich)",
        "path": "pl/pl_PL/gosia/medium/pl_PL-gosia-medium",
    },
    {
        "id": "piper:pl_PL-darkman-medium",
        "lang": "pl",
        "engine": "piper",
        "label": "Darkman (Piper, männlich)",
        "path": "pl/pl_PL/darkman/medium/pl_PL-darkman-medium",
    },
    # Türkisch
    {
        "id": "piper:tr_TR-dfki-medium",
        "lang": "tr",
        "engine": "piper",
        "label": "DFKI (Piper, männlich)",
        "path": "tr/tr_TR/dfki/medium/tr_TR-dfki-medium",
    },
    # Niederländisch
    {
        "id": "piper:nl_NL-pim-medium",
        "lang": "nl",
        "engine": "piper",
        "label": "Pim (Piper, männlich)",
        "path": "nl/nl_NL/pim/medium/nl_NL-pim-medium",
    },
    # Portugiesisch
    {
        "id": "piper:pt_BR-faber-medium",
        "lang": "pt",
        "engine": "piper",
        "label": "Faber (Piper BR, männlich)",
        "path": "pt/pt_BR/faber/medium/pt_BR-faber-medium",
    },
    # Chinesisch
    {
        "id": "piper:zh_CN-huayan-medium",
        "lang": "zh",
        "engine": "piper",
        "label": "Huayan (Piper, weiblich)",
        "path": "zh/zh_CN/huayan/medium/zh_CN-huayan-medium",
    },
]

VOICE_MAP = {v["id"]: v for v in VOICES}

WHISPER_MODELS = [
    {"id": "tiny", "label": "Tiny (schnellste CPU-Option, empfohlen für schwache Server)"},
    {"id": "base", "label": "Base (bessere Genauigkeit, für ≥4 CPU-Kerne mit AVX2)"},
    {"id": "small", "label": "Small (hohe Genauigkeit, nur für starke CPUs)"},
]
