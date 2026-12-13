"""Satzgrenzen im von Whisper erkannten Text finden."""

import re
from bisect import bisect_left

_CLOSERS = r'''[»”’“‘"')\]）】」』]*'''
_END = re.compile(
    rf"[。！？]+{_CLOSERS}|(?:[!?]+|(?<!\.)\.(?!\.)){_CLOSERS}(?=\s|$)"
)
_ABBREVIATION = re.compile(
    r"\b(?:dr|prof|mr|mrs|ms|st|bzw|usw|ca|dipl|jr|sr|etc|z\s*\.\s*b|d\s*\.\s*h)\.$",
    re.IGNORECASE,
)
_INITIAL = re.compile(r"\b[A-Za-zА-Яа-я]\.$")


def completed_sentences(
    words: list[tuple[str, float]], *, allow_final: bool,
) -> list[tuple[str, float]]:
    """Liefert vollständige Sätze samt Endzeit; ein offener Rest bleibt im Audio."""
    parts = []
    word_ends = []
    length = 0
    for word, _ in words:
        parts.append(word)
        length += len(word)
        word_ends.append(length)

    text = "".join(parts)
    sentences = []
    start = 0
    for match in _END.finditer(text):
        end = match.end()
        if not allow_final and not text[end:].strip():
            break
        sentence = text[start:end].strip()
        if sentence.endswith(".") and (
            _ABBREVIATION.search(sentence) or _INITIAL.search(sentence)
        ):
            continue
        if not any(c.isalnum() for c in sentence):
            continue
        word_index = bisect_left(word_ends, end)
        sentences.append((sentence, words[word_index][1]))
        start = end
    return sentences
