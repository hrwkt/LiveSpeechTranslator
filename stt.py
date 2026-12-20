"""CPU-optimierte Speech-to-Text-Engine auf Basis von faster-whisper."""

import os
import threading
import numpy as np
from faster_whisper import WhisperModel

from languages import DEFAULT_WHISPER_MODEL, SOURCE_LANGUAGE, WHISPER_MODEL_IDS

_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, WhisperModel] = {}
CPU_THREADS = min(max(os.cpu_count() or 4, 1), 8)
MAX_STT_CONTEXT_CHARS = 240
STT_CONTEXT_DEFAULT = (
    "Bibel, Jesus Christus, Heiliger Geist, Evangelium, Mose, Psalmen, "
    "Korinther, Thessalonicher, Offenbarung"
)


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
    if len(pcm_bytes) < 6400:  # < 0.2s bei 16kHz int16
        return [], ""

    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(audio * audio)))
    if rms < 0.004:
        return [], ""

    # Hotwords erhöhen die Chance auf Fachbegriffe, ohne einen Text vorzugeben.
    hotwords = context.strip()[:MAX_STT_CONTEXT_CHARS].rstrip() or None
    model = get_whisper_model(model_size)
    segments, _ = model.transcribe(
        audio,
        language=SOURCE_LANGUAGE,
        beam_size=3,
        best_of=1,
        vad_filter=False,
        condition_on_previous_text=False,
        no_speech_threshold=0.65,
        word_timestamps=True,
        hotwords=hotwords,
    )

    words = []
    for seg in segments:
        if seg.no_speech_prob > 0.75 and seg.avg_logprob < -1.0:
            continue
        words.extend((word.word, word.end) for word in seg.words or ())

    return words, SOURCE_LANGUAGE
