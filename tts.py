"""Multi-Engine TTS (Piper ONNX + optional Silero v5/v3) mit WAV-Ausgabe im RAM."""

import io
import os
import threading
import wave
from pathlib import Path

import numpy as np
import requests
from piper import PiperVoice

from languages import PIPER_BASE_URL, VOICE_MAP, VOICES

MODELS_DIR = Path(__file__).resolve().parent / "models" / "piper"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

_TTS_LOCK = threading.Lock()
_PIPER_CACHE: dict[str, PiperVoice] = {}
_SILERO_CACHE: dict[tuple[str, str], object] = {}
_INFERENCE_LOCKS: dict[str, threading.Lock] = {}


def _inference_lock(key: str) -> threading.Lock:
    """Piper-/Silero-Instanzen werden auch über Sitzungen hinweg nicht gleichzeitig benutzt."""
    with _TTS_LOCK:
        return _INFERENCE_LOCKS.setdefault(key, threading.Lock())

try:
    import torch
    import omegaconf  # noqa: F401
    import scipy  # noqa: F401

    SILERO_AVAILABLE = True
except ImportError:
    SILERO_AVAILABLE = False


def get_voices_for_client() -> list[dict]:
    result = []
    for v in VOICES:
        item = {
            "id": v["id"],
            "lang": v["lang"],
            "engine": v["engine"],
            "label": v["label"],
            "available": True if v["engine"] == "piper" else SILERO_AVAILABLE,
        }
        result.append(item)
    return result


def get_default_voice_for_lang(lang: str) -> str:
    for v in VOICES:
        if v["lang"] == lang:
            if v["engine"] == "silero" and not SILERO_AVAILABLE:
                continue
            return v["id"]
    for v in VOICES:
        if v["lang"] == lang and v["engine"] == "piper":
            return v["id"]
    return VOICES[0]["id"]


def _download_file(url: str, dest: Path) -> None:
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"[TTS] Lade Modell-Datei: {url}")
    with requests.get(url, stream=True, timeout=(10, 120)) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    tmp_path.replace(dest)


def _load_piper_voice(voice_cfg: dict) -> PiperVoice:
    voice_id = voice_cfg["id"]
    with _TTS_LOCK:
        if voice_id in _PIPER_CACHE:
            return _PIPER_CACHE[voice_id]

        rel_path = voice_cfg["path"]
        filename = Path(rel_path).name
        onnx_path = MODELS_DIR / f"{filename}.onnx"
        json_path = MODELS_DIR / f"{filename}.onnx.json"

        if not onnx_path.exists():
            _download_file(f"{PIPER_BASE_URL}/{rel_path}.onnx", onnx_path)
        if not json_path.exists():
            _download_file(f"{PIPER_BASE_URL}/{rel_path}.onnx.json", json_path)

        print(f"[TTS] Lade Piper-Stimme '{voice_id}'...")
        voice = PiperVoice.load(str(onnx_path), str(json_path))
        _PIPER_CACHE[voice_id] = voice
        return voice


def _load_silero_model(lang: str, model_id: str):
    if not SILERO_AVAILABLE:
        raise RuntimeError("Silero TTS ist nicht installiert (torch/omegaconf/scipy fehlen).")

    key = (lang, model_id)
    with _TTS_LOCK:
        if key in _SILERO_CACHE:
            return _SILERO_CACHE[key]

        torch.set_num_threads(min(max(os.cpu_count() or 4, 1), 4))
        print(f"[TTS] Lade Silero-Modell '{lang}/{model_id}'...")
        model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language=lang,
            speaker=model_id,
            trust_repo=True,
        )
        model.to("cpu")
        _SILERO_CACHE[key] = model
        return model


def _synth_piper(text: str, voice_cfg: dict) -> tuple[bytes, int]:
    voice = _load_piper_voice(voice_cfg)
    buf = io.BytesIO()
    with _inference_lock(f"piper:{voice_cfg['id']}"), wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buf.getvalue(), voice.config.sample_rate


def _synth_silero(text: str, voice_cfg: dict) -> tuple[bytes, int]:
    model = _load_silero_model(voice_cfg["lang"], voice_cfg["model_id"])
    sample_rate = int(voice_cfg.get("sample_rate", 48000))
    with _inference_lock(f"silero:{voice_cfg['lang']}:{voice_cfg['model_id']}"):
        audio_tensor = model.apply_tts(
            text=text,
            speaker=voice_cfg["speaker"],
            sample_rate=sample_rate,
        )
    audio_np = audio_tensor.detach().cpu().numpy()
    pcm16 = np.clip(audio_np * 32767.0, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    return buf.getvalue(), sample_rate


def synthesize_wav(text: str, voice_id: str) -> tuple[bytes, int, str]:
    """Synthetisiert Text als WAV-Bytes und gibt (wav_bytes, sample_rate, used_voice_id) zurück."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Leerer Text für TTS.")

    voice_cfg = VOICE_MAP.get(voice_id)
    if not voice_cfg:
        raise ValueError(f"Unbekannte Stimme: {voice_id}")

    if voice_cfg["engine"] == "silero":
        if not SILERO_AVAILABLE:
            fallback_id = get_default_voice_for_lang(voice_cfg["lang"])
            voice_cfg = VOICE_MAP[fallback_id]
        else:
            try:
                wav_bytes, sr = _synth_silero(cleaned, voice_cfg)
                return wav_bytes, sr, voice_cfg["id"]
            except Exception as exc:
                # Silero kann z.B. bei unerwarteten Fremdzeichen abbrechen -> sauberer Piper-Fallback
                print(f"[TTS] Silero-Fallback auf Piper wegen Fehler: {exc}")
                fallback_id = next(
                    (v["id"] for v in VOICES if v["lang"] == voice_cfg["lang"] and v["engine"] == "piper"),
                    None,
                )
                if not fallback_id:
                    raise
                voice_cfg = VOICE_MAP[fallback_id]

    wav_bytes, sr = _synth_piper(cleaned, voice_cfg)
    return wav_bytes, sr, voice_cfg["id"]
