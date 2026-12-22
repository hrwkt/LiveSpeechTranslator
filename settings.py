"""Validierte, serverseitig gespeicherte Anwendungseinstellungen."""

import json
import os
from pathlib import Path
import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from languages import (
    SOURCE_LANGUAGE,
    WHISPER_MODEL_IDS,
    TargetLanguage,
)
from pipeline_config import load_pipeline_config
from stt import MAX_STT_CONTEXT_CHARS, STT_CONTEXT_DEFAULT
from translate import TranslationOptions

pipeline_config = load_pipeline_config()


class AppSettings(BaseModel):
    """Einstellungen, die zwischen Browsern und Server-Neustarts geteilt werden."""

    model_config = ConfigDict(extra="ignore")

    source_lang: Literal["de"] = SOURCE_LANGUAGE
    target_lang: TargetLanguage = "ru"
    live_targets: tuple[TargetLanguage, ...] | None = None
    live_backend: Literal["configured", "local", "cloud"] = "configured"
    voice_id: str | None = None
    model_size: str = pipeline_config.stt.local.model
    stt_context: str = Field(default=STT_CONTEXT_DEFAULT, max_length=MAX_STT_CONTEXT_CHARS)
    translation: TranslationOptions = Field(default_factory=TranslationOptions)
    tts_enabled: bool = True
    input_mode: Literal["browser", "server"] = "browser"
    output_mode: Literal["browser", "server"] = "browser"
    input_device: str | None = None
    input_channel: int = Field(default=1, ge=0, le=64)
    output_device: str | None = None
    output_channel: int = Field(default=0, ge=0, le=64)
    tts_speed: float = Field(default=0.8, ge=0.6, le=1.2)
    echo_mute: bool = True
    vad_threshold: int = Field(default=16, ge=5, le=60)
    silence_ms: int = Field(default=pipeline_config.vad_silence_ms, ge=350, le=2500)

    @field_validator("model_size")
    @classmethod
    def validate_model_size(cls, value: str) -> str:
        if value not in WHISPER_MODEL_IDS:
            raise ValueError("Unbekanntes Whisper-Modell")
        return value


class SettingsStore:
    """Lädt Einstellungen und ersetzt die JSON-Datei atomar beim Speichern."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._settings = self._load()

    def _load(self) -> AppSettings:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return AppSettings.model_validate(data)
        except (OSError, ValueError, ValidationError):
            return AppSettings()

    def get(self) -> AppSettings:
        with self._lock:
            return self._settings.model_copy(deep=True)

    def save(self, settings: AppSettings) -> None:
        # Schlüssel weder auf Platte noch im gemeinsamen Serverzustand behalten.
        stored_settings = settings.model_copy(deep=True)
        stored_settings.translation.api_key = None
        serialized = json.dumps(
            stored_settings.model_dump(mode="json"), ensure_ascii=False, indent=2,
        ) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(
                f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            try:
                temporary.write_text(serialized, encoding="utf-8")
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)
            self._settings = stored_settings
