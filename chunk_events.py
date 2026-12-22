"""Zentrales Pydantic-Schema der Audio-Telemetrie."""

from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, computed_field, model_validator

from languages import TargetLanguage

Stage = Literal["stt", "mt", "tts", "agent"]
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
TimestampMs = Annotated[int, Field(ge=0, strict=True)]
TokenCount = Annotated[int, Field(ge=0, strict=True)]
CostSource = Literal["api", "price_table", "unavailable"]
Usd = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Confidence = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
AvgLogprob = Annotated[float, Field(allow_inf_nan=False)]
StageModelCosts = dict[Stage, dict[NonEmptyStr, Usd]]
ZERO = Decimal("0")


class ChunkEvent(BaseModel):
    """Messwerte eines Audioabschnitts; noch offene Stufen haben keinen Zeitstempel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: NonEmptyStr
    session_id: NonEmptyStr
    t_capture_ms: TimestampMs
    t_stt_done_ms: TimestampMs | None = None
    t_mt_done_ms: TimestampMs | None = None
    t_tts_done_ms: TimestampMs | None = None
    source_text_draft: str | None = None
    source_text_final: str | None = None
    confidence: Confidence | None = None
    avg_logprob: AvgLogprob | None = None
    target_lang: TargetLanguage
    translated_text: str | None = None
    translation_error: str | None = None
    tts_error: str | None = None
    prompt_tokens: TokenCount | None = None
    completion_tokens: TokenCount | None = None
    mt_latency_ms: TimestampMs | None = None
    mt_cost_source: CostSource | None = None
    audio_ref_path: NonEmptyStr | None = None
    cost_usd_stt: Usd = ZERO
    cost_usd_mt: Usd = ZERO
    cost_usd_tts: Usd = ZERO
    cost_usd_agent: Usd = ZERO
    model_names: dict[Stage, NonEmptyStr] = Field(default_factory=dict)
    cumulative_session_cost_by_stage_model_usd: StageModelCosts = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_stages(self) -> Self:
        previous = self.t_capture_ms
        for stage, timestamp in (
            ("stt", self.t_stt_done_ms), ("mt", self.t_mt_done_ms), ("tts", self.t_tts_done_ms),
        ):
            if timestamp is not None and (previous is None or timestamp < previous):
                raise ValueError("Stufenzeitpunkte müssen lückenlos und monoton sein.")
            previous = timestamp
        for stage in ("stt", "mt", "tts", "agent"):
            if getattr(self, f"cost_usd_{stage}") and stage not in self.model_names:
                raise ValueError(f"Für die Kosten der Stufe {stage} fehlt der Modellname.")
        return self

    @computed_field
    @property
    def latency_ms(self) -> int | None:
        """Zeit vom ersten aufgenommenen Sample bis zum STT-Ergebnis."""
        return None if self.t_stt_done_ms is None else self.t_stt_done_ms - self.t_capture_ms

    @computed_field
    @property
    def end_to_end_latency_ms(self) -> int | None:
        done_ms = self.t_tts_done_ms if self.t_tts_done_ms is not None else self.t_mt_done_ms
        return None if done_ms is None else done_ms - self.t_capture_ms

    @computed_field
    @property
    def cumulative_session_cost_usd(self) -> Decimal:
        return sum((cost for models in self.cumulative_session_cost_by_stage_model_usd.values()
                    for cost in models.values()), ZERO)
