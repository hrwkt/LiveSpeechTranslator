"""CPU-optimierte Speech-to-Text-Engine auf Basis von faster-whisper."""

import os
import threading
from collections.abc import Iterable, Iterator
from itertools import chain

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.transcribe import Segment

from languages import DEFAULT_WHISPER_MODEL, SOURCE_LANGUAGE, WHISPER_MODEL_IDS

_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, WhisperModel] = {}
CPU_THREADS = min(max(os.cpu_count() or 4, 1), 8)
MAX_STT_CONTEXT_CHARS = 240
STT_CONTEXT_DEFAULT = (
    "Bibel, Jesus Christus, Heiliger Geist, Evangelium, Mose, Psalmen, "
    "Korinther, Thessalonicher, Offenbarung"
)


def build_stt_prompt(glossary_terms: Iterable[str], *, priority: str = "") -> str:
    """Packt zuerst persönliche Hinweise, dann ganze Glossarbegriffe ins Prompt-Limit."""
    hints = []
    seen = set()
    remaining = MAX_STT_CONTEXT_CHARS
    for term in chain(priority.split(","), glossary_terms):
        hint = " ".join(term.split())
        key = hint.casefold()
        size = len(hint) + (2 if hints else 0)
        if hint and key not in seen and size <= remaining:
            hints.append(hint)
            seen.add(key)
            remaining -= size
    return ", ".join(hints)


def get_whisper_model(model_size: str = DEFAULT_WHISPER_MODEL) -> WhisperModel:
    if model_size not in WHISPER_MODEL_IDS:
        model_size = DEFAULT_WHISPER_MODEL

    with _MODEL_LOCK:
        if model_size not in _MODELS:
            print(f"[STT] Lade Whisper-Modell '{model_size}' (CPU int8, threads={CPU_THREADS})...")
            _MODELS[model_size] = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=CPU_THREADS,
            )
            print(f"[STT] Whisper-Modell '{model_size}' bereit.")
        return _MODELS[model_size]


class WordTimings(list):
    avg_logprob: float | None = None


def transcribe_pcm16(
    pcm_bytes: bytes,
    language: str = SOURCE_LANGUAGE,
    model_size: str = DEFAULT_WHISPER_MODEL,
    *,
    context: str = STT_CONTEXT_DEFAULT,
) -> tuple[list[tuple[str, float]], str]:
    """Transkribiert deutsches 16-kHz-Mono-PCM16 und liefert Wörter mit Endzeit.

    Der Sprachparameter bleibt für bestehende Aufrufer erhalten; Whisper nutzt
    immer Deutsch. Ein leerer Kontext schaltet Hotwords ab.
    """
    audio = speech_samples(pcm_bytes)
    if audio is None:
        return [], ""
    words = WordTimings()
    scores = []
    for segment in whisper_segments(audio, model_size, context=context, word_timestamps=True):
        words.extend((word.word, word.end) for word in segment.words or ())
        if segment.words:
            scores.append(segment.avg_logprob)
    if scores:
        words.avg_logprob = sum(scores) / len(scores)
    return words, SOURCE_LANGUAGE


def speech_samples(pcm_bytes: bytes) -> np.ndarray | None:
    if len(pcm_bytes) < 6400:  # < 0.2s bei 16kHz int16
        return None
    audio = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    return audio if float(np.sqrt(np.mean(audio * audio))) >= 0.004 else None


def whisper_segments(
    audio: np.ndarray, model_size: str, *, context: str, word_timestamps: bool = False,
) -> Iterator[Segment]:
    # Hotwords erhöhen die Chance auf Fachbegriffe, ohne einen Text vorzugeben.
    hotwords = context.strip()[:MAX_STT_CONTEXT_CHARS].rstrip() or None
    segments, _ = get_whisper_model(model_size).transcribe(
        audio,
        language=SOURCE_LANGUAGE,
        beam_size=3,
        best_of=1,
        vad_filter=False,
        condition_on_previous_text=False,
        no_speech_threshold=0.65,
        word_timestamps=word_timestamps,
        hotwords=hotwords,
    )
    for segment in segments:
        if not (segment.no_speech_prob > 0.75 and segment.avg_logprob < -1.0):
            yield segment
