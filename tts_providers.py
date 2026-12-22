"""TTS-Provider mit festen Stimmen und optionalem Prosodie-Transfer."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from decimal import Decimal
import io
from typing import Literal
import wave

from languages import TargetLanguage, VOICE_MAP
from pipeline import TTSProvider, TTSResult
from pipeline_config import TTSConfig
from tts import synthesize_wav

TTSMode = Literal["stable_voice", "reference_prosody"]
Synthesizer = Callable[[str, str], tuple[bytes, int, str]]


class TTSError(RuntimeError):
    """Kontrollierter TTS-Fehler; Textverarbeitung darf davon nicht abhängen."""


class ConfiguredTTSProvider:
    """Routing über ein Interface; stabile Stimmen bleiben frei von Referenzzustand."""

    def __init__(
        self,
        config: TTSConfig,
        *,
        reference_provider: TTSProvider | None = None,
        voice_overrides: Mapping[TargetLanguage, str] | None = None,
        synthesizer: Synthesizer = synthesize_wav,
    ) -> None:
        self.config = config
        self.reference_provider = reference_provider
        self.voices = dict(config.voices)
        for lang, voice_id in (voice_overrides or {}).items():
            voice = VOICE_MAP.get(voice_id)
            if voice is None or voice["lang"] != lang:
                raise ValueError(f"Stimme '{voice_id}' passt nicht zur Zielsprache '{lang}'.")
            self.voices[lang] = voice_id
        self._synthesizer = synthesizer

    async def synthesize(
        self,
        text: str,
        *,
        target_lang: TargetLanguage,
        mode: TTSMode | None = None,
        audio_ref_path: str | None = None,
    ) -> TTSResult:
        selected_mode = self.config.mode if mode is None else mode
        if selected_mode == "reference_prosody":
            if not self.config.reference_prosody_enabled:
                raise TTSError("reference_prosody ist per Konfiguration deaktiviert.")
            if self.reference_provider is None:
                raise TTSError("Für reference_prosody ist kein Provider konfiguriert.")
            if not audio_ref_path:
                raise TTSError("reference_prosody benötigt audio_ref_path vom Original-Chunk.")
            return await self.reference_provider.synthesize(
                text, target_lang=target_lang, mode=selected_mode, audio_ref_path=audio_ref_path,
            )
        if selected_mode != "stable_voice":
            raise TTSError(f"Unbekannter TTS-Modus: {selected_mode}")

        voice_id = self.voices[target_lang]
        try:
            wav_bytes, sample_rate, used_voice = await asyncio.to_thread(
                self._synthesizer, text, voice_id,
            )
        except Exception as exc:
            raise TTSError(f"Lokale TTS fehlgeschlagen: {exc}") from exc

        cost = Decimal(0)
        if self.config.cost_usd_per_second:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
                duration_s = Decimal(wav.getnframes()) / Decimal(wav.getframerate())
            cost = duration_s * self.config.cost_usd_per_second
        return TTSResult(
            audio_wav=wav_bytes,
            sample_rate=sample_rate,
            used_voice_id=used_voice,
            model_name=used_voice,
            cost_usd=cost,
        )


def build_tts_provider(
    config: TTSConfig,
    *,
    reference_provider: TTSProvider | None = None,
    voice_overrides: Mapping[TargetLanguage, str] | None = None,
    synthesizer: Synthesizer = synthesize_wav,
) -> ConfiguredTTSProvider:
    """Erzeugt den Provider; ein experimenteller Referenz-Provider wird explizit injiziert."""
    return ConfiguredTTSProvider(
        config,
        reference_provider=reference_provider,
        voice_overrides=voice_overrides,
        synthesizer=synthesizer,
    )
