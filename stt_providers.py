"""Austauschbare STT-Provider für deutsche 16-kHz-Mono-PCM16-Segmente."""

import asyncio
from collections.abc import Iterable
from decimal import Decimal
from io import BytesIO
import logging
import math
import os
from pathlib import Path
from statistics import mean
from typing import Literal
import wave

import httpx2
from pydantic import BaseModel, ConfigDict, SecretStr
import yaml

from audio_io import TARGET_STT_RATE
from chunk_events import NonEmptyStr
from pipeline import STTProvider, STTResult
from pipeline_config import CloudSTTConfig, LocalSTTConfig, STTConfig
from stt import build_stt_prompt, speech_samples, whisper_segments

logger = logging.getLogger(__name__)


class STTError(RuntimeError):
    """Ein Provider konnte das Audio nicht transkribieren."""

    attempts: int = 0


class _TransientCloudError(STTError):
    pass


class _Glossary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bibelbuecher: tuple[NonEmptyStr, ...] = ()
    eigennamen: tuple[NonEmptyStr, ...] = ()
    gemeindebegriffe: tuple[NonEmptyStr, ...] = ()
    korrekturen: dict[NonEmptyStr, NonEmptyStr] = {}


def load_glossary_prompt(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        glossary = _Glossary.model_validate({} if data is None else data)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"STT-Glossar konnte nicht gelesen oder validiert werden: {path}") from exc

    return build_stt_prompt((*glossary.eigennamen, *glossary.gemeindebegriffe, *glossary.bibelbuecher))


def _duration_seconds(pcm16: bytes) -> Decimal:
    if len(pcm16) % 2:
        raise ValueError("Ungültiges PCM16: unvollständiges Sample.")
    return Decimal(len(pcm16) // 2) / TARGET_STT_RATE


def _wav_bytes(pcm16: bytes) -> bytes:
    stream = BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, TARGET_STT_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm16)
    return stream.getvalue()


def _metric(value: object) -> float | None:
    if type(value) not in (float, int):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _avg_logprob(values: Iterable[object]) -> float | None:
    scores = [score for value in values if (score := _metric(value)) is not None]
    return mean(scores) if scores else None


class LocalSTTProvider:
    """faster-whisper mit CPU/int8; die Modelldaten bleiben im bestehenden Cache."""

    def __init__(self, config: LocalSTTConfig | None = None, *, prompt: str = "") -> None:
        self.config = config if config is not None else LocalSTTConfig()
        self.prompt = prompt

    async def transcribe(self, pcm16: bytes, *, source_lang: Literal["de"]) -> STTResult:
        duration = _duration_seconds(pcm16)
        return await asyncio.to_thread(self._transcribe, pcm16, duration)

    def _transcribe(self, pcm16: bytes, duration: Decimal) -> STTResult:
        audio = speech_samples(pcm16)
        if audio is None:
            return STTResult(model_name=self.config.model, source_text_final="", provider="local")
        try:
            segments = [
                segment for segment in whisper_segments(audio, self.config.model, context=self.prompt)
                if segment.text.strip()
            ]
        except Exception as exc:
            raise STTError("Lokale STT mit faster-whisper fehlgeschlagen.") from exc
        return STTResult(
            model_name=self.config.model,
            provider="local", source_text_final=" ".join(segment.text.strip() for segment in segments),
            avg_logprob=_avg_logprob(segment.avg_logprob for segment in segments),
            cost_usd=duration * self.config.cost_usd_per_second,
        )


class CloudSTTProvider:
    """Whisper-kompatibler Multipart-Upload an BASE_URL/audio/transcriptions."""

    def __init__(self, config: CloudSTTConfig, *, prompt: str = "") -> None:
        self.config = config
        self.prompt = prompt
        self._url = f"{str(config.base_url).rstrip('/')}/audio/transcriptions"
        self._api_key: SecretStr | None = None
        if config.api_key_env is not None:
            value = os.getenv(config.api_key_env, "").strip()
            if not value:
                raise ValueError(f"STT: Umgebungsvariable {config.api_key_env} ist nicht gesetzt.")
            self._api_key = SecretStr(value)

    async def transcribe(self, pcm16: bytes, *, source_lang: Literal["de"]) -> STTResult:
        duration = _duration_seconds(pcm16)
        if not pcm16:
            return STTResult(model_name=self.config.model, source_text_final="")
        data = {"model": self.config.model, "language": source_lang, "response_format": self.config.response_format}
        if self.prompt:
            data["prompt"] = self.prompt
        wav = _wav_bytes(pcm16)
        for attempt in range(self.config.retries + 1):
            try:
                response = await self._request(data, wav)
                break
            except _TransientCloudError as exc:
                if attempt == self.config.retries:
                    exc.attempts = attempt + 1
                    raise
                logger.warning("Cloud-STT: %s Neuer Versuch (%d/%d).", exc, attempt + 1, self.config.retries)
                await asyncio.sleep(0.25 * 2**attempt)
            except STTError as exc:
                exc.attempts = attempt + 1
                raise

        try:
            payload = response.json()
        except ValueError:
            payload = None
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            exc = STTError("Cloud-STT-Antwort enthält kein gültiges Textfeld.")
            exc.attempts = attempt + 1
            raise exc

        confidence = _metric(payload.get("confidence"))
        avg_logprob = _metric(payload.get("avg_logprob"))
        segments = payload.get("segments")
        if avg_logprob is None and isinstance(segments, list):
            avg_logprob = _avg_logprob(s.get("avg_logprob") for s in segments if isinstance(s, dict))
        return STTResult(
            model_name=self.config.model, source_text_final=payload["text"].strip(), provider="cloud",
            unpriced_attempts=(self.config.model,) * attempt,
            confidence=confidence if confidence is not None and 0 <= confidence <= 1 else None,
            avg_logprob=avg_logprob, cost_usd=duration * self.config.cost_usd_per_second,
        )

    async def _request(self, data: dict[str, str], wav: bytes) -> httpx2.Response:
        headers = {}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key.get_secret_value()}"
        try:
            async with asyncio.timeout(self.config.timeout_s):
                async with httpx2.AsyncClient(timeout=self.config.timeout_s) as client:
                    response = await client.post(self._url, data=data, headers=headers,
                                                 files={"file": ("segment.wav", wav, "audio/wav")})
        except (TimeoutError, httpx2.TimeoutException):
            raise _TransientCloudError("Zeitlimit für die Transkription überschritten.") from None
        except httpx2.RequestError:
            raise _TransientCloudError("Verbindungsfehler bei der Transkription.") from None
        if not response.is_success:
            code = response.status_code
            error = _TransientCloudError if code in (408, 429) or 500 <= code < 600 else STTError
            raise error(f"HTTP {code} bei der Transkription.")
        return response


class FallbackSTTProvider:
    def __init__(self, primary: STTProvider, fallback: STTProvider) -> None:
        self.primary = primary
        self.fallback = fallback

    async def transcribe(self, pcm16: bytes, *, source_lang: Literal["de"]) -> STTResult:
        try:
            return await self.primary.transcribe(pcm16, source_lang=source_lang)
        except STTError as exc:
            attempts = exc.attempts
            logger.warning("Cloud-STT fehlgeschlagen (%s); wechsle für dieses Segment auf lokale STT.", exc)
        try:
            result = await self.fallback.transcribe(pcm16, source_lang=source_lang)
        except STTError as exc:
            exc.attempts = attempts
            raise
        if isinstance(self.primary, CloudSTTProvider):
            return result.model_copy(update={"unpriced_attempts": (self.primary.config.model,) * attempts})
        return result


def build_stt_provider(config: STTConfig, *, prompt: str | None = None) -> STTProvider:
    if prompt is None:
        prompt = load_glossary_prompt(config.glossary_path)
    local = LocalSTTProvider(config.local, prompt=prompt)
    if config.provider == "local":
        return local
    if config.cloud is None:
        raise ValueError("Cloud-STT ist nicht konfiguriert.")
    cloud = CloudSTTProvider(config.cloud, prompt=prompt)
    return FallbackSTTProvider(cloud, local) if config.fallback_to_local else cloud
