"""CPU-optimierte Speech-to-Text-Engine auf Basis von faster-whisper."""

import os
import threading
import numpy as np
from faster_whisper import WhisperModel

from languages import LANGUAGES

_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, WhisperModel] = {}

ALLOWED_MODELS = {"tiny", "base", "small"}
CPU_THREADS = min(max(os.cpu_count() or 4, 1), 8)


def get_whisper_model(model_size: str = "tiny") -> WhisperModel:
    if model_size not in ALLOWED_MODELS:
        model_size = "tiny"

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
    language: str = "de",
    model_size: str = "tiny",
) -> tuple[list[tuple[str, float]], str]:
    """Transkribiert 16-kHz-Mono-PCM16 und liefert Wörter mit Endzeit."""
    if len(pcm_bytes) < 6400:  # < 0.2s bei 16kHz int16
        return [], ""

    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(audio * audio)))
    if rms < 0.004:
        return [], ""

    lang_code = None
    if language and language != "auto" and language in LANGUAGES:
        lang_code = LANGUAGES[language]["whisper"]

    model = get_whisper_model(model_size)
    segments, info = model.transcribe(
        audio,
        language=lang_code,
        beam_size=1,
        best_of=1,
        vad_filter=False,
        condition_on_previous_text=False,
        no_speech_threshold=0.65,
        word_timestamps=True,
    )

    words = []
    for seg in segments:
        if seg.no_speech_prob > 0.75 and seg.avg_logprob < -1.0:
            continue
        words.extend((word.word, word.end) for word in seg.words or ())

    detected_lang = getattr(info, "language", "") or (lang_code or "")
    return words, detected_lang
