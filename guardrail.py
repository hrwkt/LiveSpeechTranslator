"""Lokaler, regelbasierter Prüfer: keine generative Textbearbeitung."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import re
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
import yaml

from pipeline_config import AgentConfig

MODEL = "guardrail/rules-v1"
logger = logging.getLogger(__name__)
# Langsame Prüfungen dürfen keine Threads der Live-Inferenz belegen.
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="guardrail")
WORD = re.compile(r"[^\W\d_]+")
TOKEN = re.compile(r"(?<![\w-])[^\W\d_]+(?![\w-])")
REPEATED = re.compile(r"\b([^\W\d_]+)(?:\s+\1){2,}\b", re.IGNORECASE)
Term = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class Glossary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bibelbuecher: tuple[Term, ...] = Field(default=(), max_length=100)
    eigennamen: tuple[Term, ...] = Field(default=(), max_length=100)
    gemeindebegriffe: tuple[Term, ...] = Field(default=(), max_length=100)
    korrekturen: dict[Term, Term] = Field(default_factory=dict, max_length=50)

    @model_validator(mode="after")
    def validate_rules(self):
        terms = set(self.terms)
        seen = set()
        for old, new in self.korrekturen.items():
            if (not WORD.fullmatch(old) or not WORD.fullmatch(new) or new not in terms
                    or min(len(old), len(new)) < 5 or old == new or old.lower() in seen):
                raise ValueError("Korrekturen müssen eindeutige Einzelwörter auf Glossarbegriffe abbilden.")
            a, b = sorted((old.lower(), new.lower()), key=len)
            if not ((len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 1)
                    or (len(b) - len(a) == 1 and any(a == b[:i] + b[i+1:] for i in range(len(b))))):
                raise ValueError("Korrekturen dürfen maximal einen Buchstaben verändern.")
            seen.add(old.lower())
        return self

    @property
    def terms(self):
        return (*self.eigennamen, *self.gemeindebegriffe, *self.bibelbuecher)


def parse_glossary(text: str) -> Glossary:
    if len(text) > 16384:
        raise ValueError("Glossar ist zu groß (max. 16.384 Zeichen).")
    # Keine YAML-Aliase: begrenzt Struktur und Aufwand für Uploads.
    if any(isinstance(token, (yaml.AliasToken, yaml.AnchorToken)) for token in yaml.scan(text)):
        raise ValueError("YAML-Anker und Aliase sind nicht erlaubt.")
    data = yaml.safe_load(text)
    return Glossary.model_validate({} if data is None else data)


@dataclass(frozen=True)
class Review:
    chunk_id: str
    text: str
    confidence: float | None
    logprob: float | None
    pcm: bytes
    at_pause: bool
    tuning: tuple[int, float]
    glossary: Glossary
    revision: int


def inspect(review: Review, config: AgentConfig, periodic: bool) -> tuple[list[str], dict, dict]:
    reasons = []
    low = (review.confidence < config.min_confidence if review.confidence is not None
           else review.logprob is not None and review.logprob < config.min_avg_logprob)
    if low:
        reasons.append("Niedrige STT-Konfidenz")
    repeat = REPEATED.search(review.text)
    if repeat:
        reasons.append("Auffällige Wortwiederholung (nicht entfernt)")
    rules = {old.lower(): new for old, new in review.glossary.korrekturen.items()}
    correction = {}
    for word in TOKEN.finditer(review.text):
        new = rules.get(word[0].lower())
        if new is not None and new != word[0]:
            correction = {"field": "transcript", "old": word[0], "new": new,
                          "start": word.start(), "end": word.end(), "action": "annotation",
                          "reason": "Freigegebene Glossar-Schreibweise"}
            reasons.append("Glossar-Tippfehler")
            break  # höchstens eine lokale Ersetzung pro Satz
    if periodic:
        reasons.append("Periodische Prüfung")
    tuning = {}
    if reasons:
        silence, gain = review.tuning
        samples = np.frombuffer(review.pcm[:64000], dtype="<i2")[::4].astype(np.float32) / 32768
        if samples.size and np.mean(np.abs(samples) >= 0.99) >= 0.01:
            tuning["mic_gain"] = (max(config.mic_gain_min, round(gain - 0.05, 2)), "Clipping im PCM")
        if low and review.at_pause and (len(review.text.split()) <= 4 or
                review.text.rstrip()[-1:] not in (".", "!", "?", "»", "“")):
            tuning["vad_silence_ms"] = (min(config.vad_max_ms, silence + 50),
                                        "Kurzer oder nicht punktierter Abschluss mit niedriger STT-Konfidenz")
    return reasons, correction, tuning


class GuardrailController:
    def __init__(self, config, report):
        self.config = config
        self.report = report
        self.queue = asyncio.Queue(maxsize=16)
        self.count = 0
        self.last_tuned = {}
        self.task = asyncio.create_task(self.run(), name="guardrail-controller") if config.enabled else None

    def submit(self, review: Review):
        if self.task is not None:
            self.count += 1
            try:
                self.queue.put_nowait((self.count, review))
            except asyncio.QueueFull:
                logger.warning("Agent überspringt Chunk %s: Prüfwarteraum voll", review.chunk_id)

    async def run(self):
        while True:
            n, review = await self.queue.get()
            try:
                every = self.config.every_n_sentences
                periodic = bool(every and n % every == 0)
                reasons, correction, tuning = await asyncio.get_running_loop().run_in_executor(
                    _EXECUTOR, inspect, review, self.config, periodic,
                )
                if reasons:
                    await self.report(review, reasons, correction, tuning, n, self.last_tuned)
            except Exception:
                logger.exception("Agent-Prüfung für Chunk %s fehlgeschlagen", review.chunk_id)

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
