"""Web-Server (FastAPI + WebSocket) für LiveSpeechTranslator."""

import asyncio
import base64
import json
import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from languages import LANGUAGES, WHISPER_MODELS
from sentences import completed_sentences
from stt import transcribe_pcm16
from translate import translate_text
from tts import (
    SILERO_AVAILABLE,
    get_default_voice_for_lang,
    get_voices_for_client,
    synthesize_wav,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title="LiveSpeechTranslator", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TtsTestRequest(BaseModel):
    text: str = "Привет! Это тест русской речи."
    voice_id: str | None = None
    lang: str = "ru"


class TextTranslateRequest(BaseModel):
    text: str
    source_lang: str = "de"
    target_lang: str = "ru"
    voice_id: str | None = None
    tts_enabled: bool = True


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
async def get_config():
    return {
        "languages": [
            {"code": code, "name": info["name"]} for code, info in LANGUAGES.items()
        ],
        "voices": get_voices_for_client(),
        "whisper_models": WHISPER_MODELS,
        "silero_available": SILERO_AVAILABLE,
        "cpu_count": os.cpu_count() or 1,
        "defaults": {
            "source_lang": "de",
            "target_lang": "ru",
            "voice_id": get_default_voice_for_lang("ru"),
            "model_size": "tiny",
        },
    }


@app.post("/api/tts-test")
async def tts_test(req: TtsTestRequest):
    voice_id = req.voice_id or get_default_voice_for_lang(req.lang)
    try:
        wav_bytes, _, used_voice = await asyncio.to_thread(
            synthesize_wav, req.text, voice_id
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"X-Used-Voice": used_voice},
    )


@app.post("/api/translate-text")
async def api_translate_text(req: TextTranslateRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text darf nicht leer sein.")

    t0 = time.perf_counter()
    try:
        translated = await asyncio.to_thread(
            translate_text, text, req.source_lang, req.target_lang
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    translate_ms = round((time.perf_counter() - t0) * 1000)

    audio_b64 = None
    tts_ms = 0
    used_voice = None
    if req.tts_enabled and translated:
        voice_id = req.voice_id or get_default_voice_for_lang(req.target_lang)
        t1 = time.perf_counter()
        try:
            wav_bytes, _, used_voice = await asyncio.to_thread(
                synthesize_wav, translated, voice_id
            )
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"TTS-Fehler: {exc}") from exc
        tts_ms = round((time.perf_counter() - t1) * 1000)

    return {
        "source_text": text,
        "translated_text": translated,
        "translate_ms": translate_ms,
        "tts_ms": tts_ms,
        "used_voice": used_voice,
        "audio_wav_base64": audio_b64,
    }


@app.websocket("/ws/translate")
async def ws_translate(websocket: WebSocket):
    await websocket.accept()
    cfg = {
        "source_lang": "de",
        "target_lang": "ru",
        "voice_id": get_default_voice_for_lang("ru"),
        "model_size": "tiny",
        "tts_enabled": True,
    }
    stream_audio: bytearray | None = None

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            pcm_bytes = message.get("bytes")
            allow_final = True
            streaming_check = False
            if message.get("text") is not None:
                data = json.loads(message["text"])
                kind = data.get("type")
                if kind == "config":
                    cfg["source_lang"] = data.get("source_lang", cfg["source_lang"])
                    cfg["target_lang"] = data.get("target_lang", cfg["target_lang"])
                    cfg["model_size"] = data.get("model_size", cfg["model_size"])
                    cfg["tts_enabled"] = bool(data.get("tts_enabled", cfg["tts_enabled"]))
                    requested_voice = data.get("voice_id")
                    if requested_voice:
                        cfg["voice_id"] = requested_voice
                    else:
                        cfg["voice_id"] = get_default_voice_for_lang(cfg["target_lang"])

                    await websocket.send_json({"type": "config_ack", "config": cfg})
                    continue
                if kind == "audio_start":
                    stream_audio = bytearray()
                    continue
                if kind in {"audio_check", "audio_end"} and stream_audio is not None:
                    streaming_check = kind == "audio_check"
                    allow_final = not streaming_check or data.get("at_pause") is True
                    pcm_bytes = bytes(stream_audio)
                    if not streaming_check:
                        stream_audio = None
                else:
                    continue
            elif pcm_bytes and stream_audio is not None:
                stream_audio.extend(pcm_bytes)
                continue

            if not pcm_bytes:
                if message.get("text") is not None:
                    await websocket.send_json({"type": "status", "state": "idle"})
                continue

            t_stt0 = time.perf_counter()
            await websocket.send_json({"type": "status", "state": "stt"})
            try:
                words, detected_lang = await asyncio.to_thread(
                    transcribe_pcm16, pcm_bytes, cfg["source_lang"], cfg["model_size"],
                )
                sentences = completed_sentences(words, allow_final=allow_final)
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": f"STT-Fehler: {exc}"})
                continue
            stt_ms = round((time.perf_counter() - t_stt0) * 1000)

            if not sentences:
                state = "waiting_sentence" if streaming_check else "idle"
                await websocket.send_json({"type": "status", "state": state})
                continue

            if streaming_check:
                # Nur bestätigte Sätze entfernen; den offenen Satz erneut als Audio erkennen.
                last_end = sentences[-1][1]
                del stream_audio[:int(last_end * 16000) * 2]

            for stt_text, _ in sentences:
                req_id = uuid.uuid4().hex[:8]
                t_start = time.perf_counter()
                await websocket.send_json(
                    {
                        "type": "transcript",
                        "id": req_id,
                        "text": stt_text,
                        "detected_lang": detected_lang,
                        "stt_ms": stt_ms,
                    }
                )

                await websocket.send_json({"type": "status", "state": "translate", "id": req_id})
                try:
                    t_tr0 = time.perf_counter()
                    translated = await asyncio.to_thread(
                        translate_text,
                        stt_text,
                        cfg["source_lang"],
                        cfg["target_lang"],
                    )
                    translate_ms = round((time.perf_counter() - t_tr0) * 1000)
                except Exception as exc:
                    await websocket.send_json(
                        {"type": "error", "message": f"Übersetzungsfehler: {exc}"}
                    )
                    continue

                await websocket.send_json(
                    {
                        "type": "translation",
                        "id": req_id,
                        "text": translated,
                        "translate_ms": translate_ms,
                    }
                )

                if cfg["tts_enabled"] and translated:
                    await websocket.send_json({"type": "status", "state": "tts", "id": req_id})
                    try:
                        t_tts0 = time.perf_counter()
                        wav_bytes, sr, used_voice = await asyncio.to_thread(
                            synthesize_wav,
                            translated,
                            cfg["voice_id"],
                        )
                        tts_ms = round((time.perf_counter() - t_tts0) * 1000)
                        total_ms = stt_ms + round((time.perf_counter() - t_start) * 1000)

                        await websocket.send_json(
                            {
                                "type": "audio_meta",
                                "id": req_id,
                                "tts_ms": tts_ms,
                                "total_ms": total_ms,
                                "voice": used_voice,
                                "sample_rate": sr,
                            }
                        )
                        await websocket.send_bytes(wav_bytes)
                    except Exception as exc:
                        await websocket.send_json(
                            {"type": "error", "message": f"TTS-Fehler: {exc}"}
                        )

                await websocket.send_json({"type": "status", "state": "idle", "id": req_id})

    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
