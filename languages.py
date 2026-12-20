"""Sprach- und Stimmenkonfiguration für STT, Übersetzung und TTS."""

from typing import Literal

SOURCE_LANGUAGE = "de"
TargetLanguage = Literal["ru", "en"]
TARGET_LANGUAGES: dict[TargetLanguage, str] = {
    "ru": "Russisch (Русский)",
    "en": "Englisch (English)",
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
]

VOICE_MAP = {v["id"]: v for v in VOICES}

DEFAULT_WHISPER_MODEL = "small"
WHISPER_MODELS = [
    {"id": "tiny", "label": "Tiny (am schnellsten, geringste Genauigkeit)"},
    {"id": "base", "label": "Base (schnelle Alternative)"},
    {"id": "small", "label": "Small (Standard, gute Genauigkeit)"},
    {"id": "large-v3-turbo", "label": "Large-v3-Turbo (höhere Genauigkeit, langsamer auf CPU)"},
]
WHISPER_MODEL_IDS = {model["id"] for model in WHISPER_MODELS}
