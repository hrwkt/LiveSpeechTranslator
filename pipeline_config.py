"""Validierte Konfiguration für die Audio-Pipeline."""

import os
from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from chunk_events import NonEmptyStr, Usd, ZERO
from languages import DEFAULT_WHISPER_MODEL, TargetLanguage, VOICE_MAP, WHISPER_MODEL_IDS

CONFIG_PATH = Path(__file__).with_name("config.yaml")


class CaptureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    vad_silence_ms: int = Field(default=700, ge=350, le=2500)
    mic_gain: float = Field(default=1.0, ge=0.1, le=10)
    min_segment_ms: int = Field(default=300, ge=32, le=60000)
    max_segment_ms: int = Field(default=12000, ge=32, le=60000)

    @model_validator(mode="after")
    def validate_segment_limits(self) -> Self:
        if self.min_segment_ms > self.max_segment_ms:
            raise ValueError("min_segment_ms darf nicht größer als max_segment_ms sein.")
        return self


class LocalSTTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = DEFAULT_WHISPER_MODEL
    cost_usd_per_second: Usd = ZERO

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if value not in WHISPER_MODEL_IDS:
            raise ValueError("Unbekanntes faster-whisper-Modell.")
        return value


class CloudSTTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    base_url: AnyHttpUrl
    model: NonEmptyStr = "whisper-1"
    api_key_env: NonEmptyStr | None = "STT_API_KEY"
    response_format: Literal["json", "verbose_json"] = "verbose_json"
    timeout_s: float = Field(default=8.0, gt=0, allow_inf_nan=False)
    retries: int = Field(default=0, ge=0, le=3)
    cost_usd_per_second: Usd = ZERO

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        if any(part is not None for part in (value.username, value.password, value.query, value.fragment)):
            raise ValueError("STT-Basis-URL ohne Zugangsdaten, Query oder Fragment angeben.")
        return value


class STTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["local", "cloud"] = "local"
    glossary_path: Path | None = None
    local: LocalSTTConfig = Field(default_factory=LocalSTTConfig)
    cloud: CloudSTTConfig | None = None
    fallback_to_local: bool = True

    @model_validator(mode="after")
    def validate_provider(self) -> Self:
        if self.provider == "cloud" and self.cloud is None:
            raise ValueError("Bei STT-Provider 'cloud' muss stt.cloud konfiguriert sein.")
        return self


class TokenPrices(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: Usd
    completion: Usd


class TranslationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    models: dict[TargetLanguage, NonEmptyStr] = Field(default_factory=lambda: {
        "ru": "openai/gpt-4.1-mini", "en": "openai/gpt-4.1-mini",
    })
    glossary_path: Path | None = None
    timeout_s: float = Field(default=12, gt=0, allow_inf_nan=False)
    prices_usd_per_million_tokens: dict[NonEmptyStr, TokenPrices] = Field(default_factory=dict)


class TTSConfig(BaseModel):
    """Feste lokale Stimmen; Prosodie-Transfer ist bewusst separat freizuschalten."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["stable_voice", "reference_prosody"] = "stable_voice"
    reference_prosody_enabled: bool = False
    voices: dict[TargetLanguage, NonEmptyStr] = Field(default_factory=lambda: {
        "ru": "piper:ru_RU-irina-medium", "en": "piper:en_US-lessac-medium",
    })
    cost_usd_per_second: Usd = ZERO

    @field_validator("voices")
    @classmethod
    def validate_voices(cls, voices: dict[TargetLanguage, str]) -> dict[TargetLanguage, str]:
        if set(voices) != {"ru", "en"}:
            raise ValueError("Für Russisch und Englisch muss je eine stabile Stimme konfiguriert sein.")
        for lang, voice_id in voices.items():
            voice = VOICE_MAP.get(voice_id)
            if voice is None or voice["lang"] != lang:
                raise ValueError(f"Stimme '{voice_id}' passt nicht zur Zielsprache '{lang}'.")
        return voices


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    every_n_sentences: int = Field(default=10, ge=0)
    min_confidence: float = Field(default=0.65, ge=0, le=1)
    min_avg_logprob: float = Field(default=-0.8, le=0, allow_inf_nan=False)
    tuning: Literal["suggest", "auto"] = "suggest"
    vad_min_ms: int = Field(default=500, ge=350, le=2500)
    vad_max_ms: int = Field(default=1200, ge=350, le=2500)
    mic_gain_min: float = Field(default=0.8, ge=0.1, le=10)
    mic_gain_max: float = Field(default=1.5, ge=0.1, le=10)
    cooldown_sentences: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def validate_tuning_limits(self) -> Self:
        if self.vad_min_ms > self.vad_max_ms or self.mic_gain_min > self.mic_gain_max:
            raise ValueError("Agent: Min-Grenzen dürfen nicht größer als Max-Grenzen sein.")
        return self


class PipelineConfig(CaptureConfig):
    source_lang: Literal["de"]
    target_languages: tuple[TargetLanguage, ...] = Field(min_length=1)
    max_context_sentences: int = Field(default=3, ge=0)
    stt: STTConfig = Field(default_factory=STTConfig)
    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    usd_to_eur: Decimal = Field(default=Decimal("0.92"), gt=0, allow_inf_nan=False)

    openrouter_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def validate_target_languages(self) -> Self:
        if len(set(self.target_languages)) != len(self.target_languages):
            raise ValueError("Zielsprachen dürfen nicht doppelt vorkommen.")
        if set(self.target_languages) - self.translation.models.keys():
            raise ValueError("Für jede Zielsprache muss ein Übersetzungsmodell konfiguriert sein.")
        return self

    def capture_config(self) -> CaptureConfig:
        return CaptureConfig.model_validate(self.model_dump(include=set(CaptureConfig.model_fields)))


def load_pipeline_config(path: Path = CONFIG_PATH) -> PipelineConfig:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Ungültiges YAML in {path}.") from exc
    if not isinstance(values, dict) or "openrouter_api_key" in values:
        raise ValueError("config.yaml muss ein Mapping ohne API-Schlüssel sein.")
    config = PipelineConfig.model_validate({
        **values, "openrouter_api_key": os.getenv("OPENROUTER_API_KEY") or None,
    })
    for name, stage in (("stt", config.stt), ("translation", config.translation)):
        glossary = stage.glossary_path
        if glossary is not None and not glossary.is_absolute():
            stage = stage.model_copy(update={"glossary_path": path.resolve().parent / glossary})
            config = config.model_copy(update={name: stage})
    return config
