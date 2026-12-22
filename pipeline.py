"""Asynchrone Audio-Pipeline mit austauschbaren Providern pro Sitzung."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic_ns
from typing import TYPE_CHECKING, Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from chunk_events import (
    AvgLogprob, ChunkEvent, Confidence, CostSource, NonEmptyStr, Stage, StageModelCosts,
    TimestampMs, TokenCount, Usd, ZERO,
)
from languages import TargetLanguage
from pipeline_config import PipelineConfig, load_pipeline_config
from translate import TranslationError
from translation_context import RollingContext, SentencePair

if TYPE_CHECKING:
    from audio_capture import CapturedSegment


class ModelUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_name: NonEmptyStr
    cost_usd: Usd = ZERO


class STTResult(ModelUsage):
    source_text_draft: str | None = None
    source_text_final: str | None = None
    confidence: Confidence | None = None
    avg_logprob: AvgLogprob | None = None
    provider: Literal["local", "cloud"] | None = None
    unpriced_attempts: tuple[str, ...] = ()


class TranslationResult(ModelUsage):
    translated_text: NonEmptyStr
    prompt_tokens: TokenCount | None = None
    completion_tokens: TokenCount | None = None
    mt_latency_ms: TimestampMs | None = None
    mt_cost_source: CostSource | None = None

    def telemetry_fields(self, *, json_mode: bool = False) -> dict:
        return self.model_dump(mode="json" if json_mode else "python", include={
            "prompt_tokens", "completion_tokens", "mt_latency_ms", "mt_cost_source",
        })


class TTSResult(ModelUsage):
    audio_wav: bytes
    sample_rate: int | None = None
    used_voice_id: str | None = None


class STTProvider(Protocol):
    async def transcribe(self, pcm16: bytes, *, source_lang: Literal["de"]) -> STTResult: ...


class TranslationProvider(Protocol):
    async def translate(
        self, text: str, *, source_lang: Literal["de"], target_lang: TargetLanguage,
        context: tuple[SentencePair, ...],
    ) -> TranslationResult: ...


class TTSProvider(Protocol):
    async def synthesize(
        self, text: str, *, target_lang: TargetLanguage, mode: Literal["stable_voice", "reference_prosody"] = "stable_voice",
        audio_ref_path: str | None = None,
    ) -> TTSResult: ...


class TelemetryBus(Protocol):
    async def publish(self, event: ChunkEvent) -> None: ...


def monotonic_ms() -> int:
    return monotonic_ns() // 1_000_000


@dataclass(frozen=True)
class TranslationOutcome:
    done_ms: int
    latency_ms: int
    result: TranslationResult | None = None
    error: str | None = None


class FinalChunkTranslator:
    """Übersetzt ganze Final-Chunks parallel, mit geordnetem Kontext je Sitzung."""

    def __init__(self, max_context_sentences: int = 3) -> None:
        self.context = RollingContext(max_context_sentences)
        self._lock = asyncio.Lock()

    async def translate(
        self, provider: TranslationProvider, text: str, *, source_lang: Literal["de"],
        target_languages: tuple[TargetLanguage, ...], clock_ms: Callable[[], int] = monotonic_ms,
    ) -> dict[TargetLanguage, TranslationOutcome]:
        if not text.strip():
            return {}

        async def run(lang: TargetLanguage) -> TranslationOutcome:
            started = clock_ms()
            try:
                result = await provider.translate(
                    text, source_lang=source_lang, target_lang=lang, context=self.context.snapshot(lang),
                )
            except TranslationError as exc:
                done = clock_ms()
                return TranslationOutcome(done, done - started, error=str(exc))
            done = clock_ms()
            latency = result.mt_latency_ms if result.mt_latency_ms is not None else done - started
            return TranslationOutcome(done, latency, result=result)

        async with self._lock:
            outcomes = dict(zip(target_languages, await asyncio.gather(*(run(lang) for lang in target_languages))))
            for lang, outcome in outcomes.items():
                if outcome.result is not None:
                    self.context.record(lang, text, outcome.result.translated_text)
            return outcomes


@dataclass(frozen=True)
class PipelineResult:
    event: ChunkEvent
    audio_wav: bytes | None = None
    additional_events: tuple[ChunkEvent, ...] = ()


class AudioPipeline:
    """Verarbeitet bereits segmentiertes PCM16; eine Instanz pro Sitzung."""

    def __init__(
        self, session_id: str, *, stt: STTProvider | None = None, translation: TranslationProvider | None = None,
        tts: TTSProvider, telemetry: TelemetryBus, config: PipelineConfig | None = None,
        clock_ms: Callable[[], int] = monotonic_ms,
    ) -> None:
        self.session_id = session_id
        self.config = config if config is not None else load_pipeline_config()
        if stt is None:
            from stt_providers import build_stt_provider

            stt = build_stt_provider(self.config.stt)
        if translation is None:
            from translation_providers import OpenRouterTranslationProvider

            translation = OpenRouterTranslationProvider(self.config.translation, self.config.openrouter_api_key)
        self.stt = stt
        self.translation = translation
        self.tts = tts
        self.telemetry = telemetry
        self.clock_ms = clock_ms
        self._costs: StageModelCosts = {}
        self._final_translation = FinalChunkTranslator(self.config.max_context_sentences)
        self._lock = asyncio.Lock()

    async def process_chunk(
        self, pcm16: bytes, *, t_capture_ms: int, target_lang: TargetLanguage,
        tts_enabled: bool = True, audio_ref_path: str | None = None,
        agent_usage: ModelUsage | None = None,
    ) -> PipelineResult:
        """t_capture_ms stammt aus derselben monotonen Uhr wie die Stufenzeitpunkte."""
        chunk = ChunkEvent(
            chunk_id=uuid4().hex, session_id=self.session_id, t_capture_ms=t_capture_ms,
            target_lang=target_lang, audio_ref_path=audio_ref_path,
        )
        return await self._process(pcm16, chunk, tts_enabled=tts_enabled, agent_usage=agent_usage)

    async def process_segment(
        self, segment: CapturedSegment, *, tts_enabled: bool = True,
        agent_usage: ModelUsage | None = None,
    ) -> PipelineResult:
        """Übernimmt die Capture-Daten und hält die WAV-Referenz bis nach TTS fest."""
        try:
            return await self._process(
                segment.pcm16, segment.event, tts_enabled=tts_enabled, agent_usage=agent_usage,
            )
        finally:
            # Bei Ringpuffer-Überlauf darf die Datei erst nach dieser Freigabe gelöscht werden.
            segment.release()

    async def _process(
        self, pcm16: bytes, chunk: ChunkEvent, *, tts_enabled: bool, agent_usage: ModelUsage | None,
    ) -> PipelineResult:
        if chunk.session_id != self.session_id:
            raise ValueError("Das Segment gehört zu einer anderen Sitzung.")
        if chunk.target_lang not in self.config.target_languages:
            raise ValueError(f"Nicht konfigurierte Zielsprache: {chunk.target_lang}")
        async with self._lock:
            if chunk.t_capture_ms > self.clock_ms():
                raise ValueError("Der Aufnahmezeitpunkt liegt in der Zukunft.")

            stt = await self.stt.transcribe(pcm16, source_lang=self.config.source_lang)
            stt_done = self.clock_ms()
            outcomes = await self._final_translation.translate(
                self.translation, stt.source_text_final or "", source_lang=self.config.source_lang,
                target_languages=self.config.target_languages, clock_ms=self.clock_ms,
            )
            primary = chunk.target_lang
            tts_done = None
            tts_error = None
            audio_wav = None
            usages: dict[TargetLanguage, dict[Stage, ModelUsage]] = {primary: {"stt": stt}}
            if agent_usage is not None:
                usages[primary]["agent"] = agent_usage
            for lang, outcome in outcomes.items():
                usage = usages.setdefault(lang, {})
                if outcome.result is not None:
                    usage["mt"] = outcome.result
            mt = usages[primary].get("mt")
            if tts_enabled and isinstance(mt, TranslationResult):
                try:
                    if self.config.tts.mode == "reference_prosody":
                        tts = await self.tts.synthesize(
                            mt.translated_text, target_lang=primary, mode="reference_prosody",
                            audio_ref_path=chunk.audio_ref_path,
                        )
                    else:
                        # Der stabile Modus benötigt und liest keine Original-Audiodatei.
                        tts = await self.tts.synthesize(mt.translated_text, target_lang=primary)
                    tts_done = self.clock_ms()
                    usages[primary]["tts"] = tts
                    audio_wav = tts.audio_wav
                except Exception as exc:
                    # Audio ist optional: Das bereits übersetzte Event muss trotzdem publiziert werden.
                    tts_error = str(exc) or exc.__class__.__name__

            costs = {stage: models.copy() for stage, models in self._costs.items()}
            for usage in usages.values():
                for stage, entry in usage.items():
                    if isinstance(entry, TranslationResult) and entry.mt_cost_source == "unavailable":
                        continue
                    models = costs.setdefault(stage, {})
                    models[entry.model_name] = models.get(entry.model_name, ZERO) + entry.cost_usd

            def build_event(lang: TargetLanguage) -> ChunkEvent:
                outcome = outcomes.get(lang)
                result = outcome.result if outcome else None
                usage = usages[lang]
                metrics = result.telemetry_fields() if result else {}
                if outcome is not None:
                    metrics["mt_latency_ms"] = outcome.latency_ms
                return ChunkEvent(
                    chunk_id=chunk.chunk_id, session_id=chunk.session_id, t_capture_ms=chunk.t_capture_ms,
                    target_lang=lang, audio_ref_path=chunk.audio_ref_path, t_stt_done_ms=stt_done,
                    t_mt_done_ms=outcome.done_ms if outcome and result else None,
                    t_tts_done_ms=tts_done if lang == primary else None,
                    source_text_draft=stt.source_text_draft, source_text_final=stt.source_text_final,
                    confidence=stt.confidence, avg_logprob=stt.avg_logprob,
                    translated_text=result.translated_text if result else None,
                    translation_error=outcome.error if outcome else None,
                    tts_error=tts_error if lang == primary else None,
                    model_names={stage: entry.model_name for stage, entry in usage.items()},
                    cumulative_session_cost_by_stage_model_usd=costs,
                    **metrics, **{f"cost_usd_{stage}": entry.cost_usd for stage, entry in usage.items()},
                )

            events = tuple(build_event(lang) for lang in usages)
            self._costs = costs
            for event in events:
                await self.telemetry.publish(event)
            return PipelineResult(event=events[0], audio_wav=audio_wav, additional_events=events[1:])
