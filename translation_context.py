"""Begrenzter, nach Zielsprache getrennter Predigtkontext."""

import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import TypeAdapter

from chunk_events import NonEmptyStr
from languages import TargetLanguage
from sentences import split_final_text

_MAX_SENTENCE_CHARS = 1000
_MAX_GLOSSARY_CHARS = 2000
_GLOSSARY = TypeAdapter(dict[NonEmptyStr, dict[TargetLanguage, NonEmptyStr]])


@dataclass(frozen=True)
class SentencePair:
    source_text: str
    translated_text: str


class RollingContext:
    def __init__(self, max_sentences: int = 3) -> None:
        self._pairs: dict[TargetLanguage, deque[SentencePair]] = {
            lang: deque(maxlen=max_sentences) for lang in ("ru", "en")
        }

    def snapshot(self, lang: TargetLanguage) -> tuple[SentencePair, ...]:
        return tuple(self._pairs[lang])

    def record(self, lang: TargetLanguage, source: str, translated: str) -> None:
        if not self._pairs[lang].maxlen:
            return
        source_sentences, target_sentences = split_final_text(source), split_final_text(translated)
        # Kein geratenes Alignment, wenn das Modell Sätze aufteilt oder zusammenzieht.
        if len(source_sentences) != len(target_sentences):
            return
        for de, target in zip(source_sentences, target_sentences):
            if max(len(de), len(target)) <= _MAX_SENTENCE_CHARS:
                self._pairs[lang].append(SentencePair(de, target))

    def clear(self) -> None:
        for pairs in self._pairs.values():
            pairs.clear()


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


class SermonGlossary:
    def __init__(self, path: Path | None) -> None:
        self._entries = []
        if path is None:
            return
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            terms = _GLOSSARY.validate_python({} if raw is None else raw)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"Übersetzungsglossar konnte nicht gelesen oder validiert werden: {path}") from exc
        for term, translations in terms.items():
            pattern = re.compile(rf"(?<!\w){re.escape(_normalized(term))}(?!\w)")
            self._entries.append((term, pattern, translations))

    def _matching_terms(self, lang: TargetLanguage, text: str) -> set[str]:
        text = _normalized(text)
        spans = sorted((match.start(), -match.end(), term)
                       for term, pattern, targets in self._entries if lang in targets
                       for match in pattern.finditer(text))
        matched = set()
        last_end = 0
        for start, neg_end, term in spans:
            if start >= last_end:
                matched.add(term)
                last_end = -neg_end
        return matched

    def relevant(self, lang: TargetLanguage, text: str, context: tuple[SentencePair, ...]) -> dict[str, str]:
        # „1. Johannes“ und „Johannes“ nur dann beide anbieten, wenn sie separat vorkommen.
        current = self._matching_terms(lang, text)
        previous = set().union(*(self._matching_terms(lang, pair.source_text) for pair in context))
        # Aktueller Satz zuerst; innerhalb einer Gruppe gilt die Reihenfolge in der YAML-Datei.
        matches = [(term not in current, term, targets[lang])
                   for term, _, targets in self._entries if term in current or term in previous]
        glossary = {}
        remaining = _MAX_GLOSSARY_CHARS
        for _, term, target in sorted(matches, key=lambda item: item[0]):
            size = len(json.dumps({term: target}, ensure_ascii=False))
            if size <= remaining:
                glossary[term] = target
                remaining -= size
        return glossary
