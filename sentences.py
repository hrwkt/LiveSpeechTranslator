"""Satzgrenzen im von Whisper erkannten Text finden."""

import re
from bisect import bisect_left
from collections.abc import Iterator

_OPENING_CHARS = '''„“‚‘"'«»([{'''
_CLOSING_CHARS = '''»”’“‘"')]）】」』'''
_CLOSERS = rf"[{re.escape(_CLOSING_CHARS)}]*"
_END = re.compile(
    rf"[。！？]+{_CLOSERS}|(?:[!?]+|(?<!\.)\.(?!\.)){_CLOSERS}(?=\s|$)"
)
_ABBREVIATION = re.compile(
    r"\b(?:dr|prof|mr|mrs|ms|st|bzw|usw|ca|dipl|jr|sr|etc|bspw|ggf|evtl|sog|"
    r"vgl|nr|abs|abb|bd|kap|chr|gen|ex|lev|num|dtn|deut|mos|sam|kö|kön|chron|"
    r"mak|makk|ps|spr|pred|mt|matth|mk|lk|luk|joh|apg|röm|kor|gal|eph|phil|kol|"
    r"thess|tim|tit|hebr|jak|petr|jud|offb)\.$",
    re.IGNORECASE,
)
# Erfasst auch mehrteilige Kürzel wie „z. B.“, „d. h.“ und „u. Ä.“.
_INITIAL = re.compile(r"\b[^\W\d_]\.$")
_BIBLE_ORDINAL = re.compile(r"(?<![\w.,:])(?:[1-5]|I{1,3}|IV|V)\.$")
_BIBLE_BOOK = re.compile(
    r"\s+(?:buch|brief|mos(?:e)?|sam(?:uel)?|kö(?:n(?:ige)?)?|chr(?:on(?:ik)?)?|"
    r"mak(?:k(?:abäer)?)?|(?:kor(?:inther)?|thess(?:alonicher)?|tim(?:otheus)?|"
    r"petr(?:us)?|joh(?:annes)?)(?:brief)?)\b",
    re.IGNORECASE,
)
_REFERENCE_LEAD = re.compile(
    r"\b(?:(?:aus|in)\s+(?:(?:dem|den|der)\s+)?|"
    r"(?:im|vom|zum|siehe|lies|lesen|vgl\.)\s+)$",
    re.IGNORECASE,
)


def _continues_after_period(sentence: str, following: str) -> bool:
    if _ABBREVIATION.search(sentence) or _INITIAL.search(sentence):
        return True
    ordinal = _BIBLE_ORDINAL.search(sentence)
    if not ordinal:
        return False
    if _BIBLE_BOOK.match(following):
        return True
    # Bei einer Pause kann der Buchname im nächsten Audiostück folgen.
    # Andere Zahlen am Satzende (z. B. „Psalm 3.“) bleiben Satzgrenzen.
    lead = sentence[:ordinal.start()]
    return not following and (
        not lead.lstrip(_OPENING_CHARS).strip() or _REFERENCE_LEAD.search(lead) is not None
    )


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

    return [(sentence, words[bisect_left(word_ends, end)][1])
            for sentence, end in _completed_spans("".join(parts), allow_final=allow_final)]


def split_final_text(text: str) -> list[str]:
    """Teilt finalisierten Text; ein nicht punktierter Schluss zählt als finaler Satz."""
    spans = list(_completed_spans(text, allow_final=True))
    tail = text[spans[-1][1] if spans else 0:].strip()
    return [sentence for sentence, _ in spans] + ([tail] if any(c.isalnum() for c in tail) else [])


def _completed_spans(text: str, *, allow_final: bool) -> Iterator[tuple[str, int]]:
    text_end = len(text.rstrip())
    start = 0
    for match in _END.finditer(text):
        end = match.end()
        if not allow_final and end == text_end:
            break
        sentence = text[start:end].strip()
        punctuated = sentence.rstrip(_CLOSING_CHARS)
        if punctuated.endswith(".") and _continues_after_period(punctuated, text[end:text_end]):
            continue
        if not any(c.isalnum() for c in sentence):
            continue
        yield sentence, end
        start = end
