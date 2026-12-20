"""Web-Server (FastAPI + WebSocket) für LiveSpeechTranslator."""

import asyncio
import base64
from collections import deque
import json
import os
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel

from audio_io import ServerAudioCapture, list_audio_devices, server_player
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

app = FastAPI(title="LiveSpeechTranslator", version="2.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TtsTestRequest(BaseModel):
    text: str = "Привет! Это тест русской речи."
    voice_id: str | None = None
    lang: str = "ru"
    output_mode: str = "browser"
    output_device: str | None = None
    output_channel: int = 0
    tts_speed: float = 1.0


class TextTranslateRequest(BaseModel):
    text: str
    source_lang: str = "de"
    target_lang: str = "ru"
    voice_id: str | None = None
    tts_enabled: bool = True
    output_mode: str = "browser"
    output_device: str | None = None
    output_channel: int = 0
    tts_speed: float = 1.0


class ServerPlayRequest(BaseModel):
    audio_wav_base64: str
    output_device: str | None = None
    output_channel: int = 0
    tts_speed: float = 1.0


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/audio-devices")
async def api_audio_devices(refresh: bool = False):
    return await asyncio.to_thread(list_audio_devices, refresh)


@app.get("/api/config")
async def get_config():
    devices = await asyncio.to_thread(list_audio_devices, False)
    return {
        "languages": [
            {"code": code, "name": info["name"]} for code, info in LANGUAGES.items()
        ],
        "voices": get_voices_for_client(),
        "whisper_models": WHISPER_MODELS,
        "silero_available": SILERO_AVAILABLE,
        "cpu_count": os.cpu_count() or 1,
        "audio_devices": devices,
        "defaults": {
            "source_lang": "de",
            "target_lang": "ru",
            "voice_id": get_default_voice_for_lang("ru"),
            "model_size": "tiny",
            "input_mode": "browser",
            "output_mode": "browser",
            "input_channel": 1,
            "output_channel": 0,
            "tts_speed": 0.8,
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

    if req.output_mode == "server":
        try:
            server_player.enqueue(
                wav_bytes,
                device_id=req.output_device,
                channel=req.output_channel,
                speed=req.tts_speed,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Server-Audio-Fehler: {exc}") from exc
        return {
            "ok": True,
            "played_on": "server",
            "used_voice": used_voice,
        }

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

        if req.output_mode == "server":
            server_player.enqueue(
                wav_bytes,
                device_id=req.output_device,
                channel=req.output_channel,
                speed=req.tts_speed,
            )

    return {
        "source_text": text,
        "translated_text": translated,
        "translate_ms": translate_ms,
        "tts_ms": tts_ms,
        "used_voice": used_voice,
        "audio_wav_base64": audio_b64,
        "played_on": req.output_mode if (req.tts_enabled and translated) else None,
    }


@app.post("/api/server-play")
async def api_server_play(req: ServerPlayRequest):
    try:
        wav_bytes = base64.b64decode(req.audio_wav_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ungültiges Audio: {exc}") from exc

    server_player.enqueue(
        wav_bytes,
        device_id=req.output_device,
        channel=req.output_channel,
        speed=req.tts_speed,
    )
    return {"ok": True}


@app.post("/api/stop-playback")
async def api_stop_playback():
    server_player.stop_all()
    return {"ok": True}


@app.websocket("/ws/translate")
async def ws_translate(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    ws_send_lock = asyncio.Lock()

    cfg = {
        "source_lang": "de",
        "target_lang": "ru",
        "voice_id": get_default_voice_for_lang("ru"),
        "model_size": "tiny",
        "tts_enabled": True,
        "input_mode": "browser",
        "output_mode": "browser",
        "input_device": None,
        "input_channel": 1,
        "output_device": None,
        "output_channel": 0,
        "tts_speed": 0.8,
        "echo_mute": True,
        "vad_threshold": 16,
        "silence_ms": 700,
    }

    stream_audio: bytearray | None = None
    client_playing = False

    # Zustand für serverseitigen Audio-Input
    capture: ServerAudioCapture | None = None
    server_pcm_buffer = bytearray()
    server_buf_lock = threading.Lock()
    capture_queue: asyncio.Queue[tuple] = asyncio.Queue()
    capture_check_queue: asyncio.Queue[bool | None] = asyncio.Queue(maxsize=1)
    capture_worker_task: asyncio.Task | None = None
    capture_check_task: asyncio.Task | None = None

    vad_state = {
        "pre_roll": deque(maxlen=6),
        "is_speaking": False,
        "last_voice_time": 0.0,
        "last_sentence_check": 0.0,
        "last_level_emit": 0.0,
        "last_vad_label": "",
    }

    async def safe_send_json(payload: dict) -> None:
        async with ws_send_lock:
            await websocket.send_json(payload)

    async def safe_send_audio(meta: dict, wav_bytes: bytes) -> None:
        async with ws_send_lock:
            await websocket.send_json(meta)
            await websocket.send_bytes(wav_bytes)

    async def process_pcm(
        pcm_bytes: bytes,
        *,
        streaming_check: bool,
        allow_final: bool,
        snapshot_len: int | None = None,
        is_server_buf: bool = False,
    ) -> None:
        if not pcm_bytes:
            await safe_send_json({"type": "status", "state": "idle"})
            return

        t_stt0 = time.perf_counter()
        await safe_send_json({"type": "status", "state": "stt"})
        try:
            words, detected_lang = await asyncio.to_thread(
                transcribe_pcm16, pcm_bytes, cfg["source_lang"], cfg["model_size"]
            )
            sentences = completed_sentences(words, allow_final=allow_final)
        except Exception as exc:
            await safe_send_json({"type": "error", "message": f"STT-Fehler: {exc}"})
            return
        stt_ms = round((time.perf_counter() - t_stt0) * 1000)

        if not sentences:
            state = "waiting_sentence" if streaming_check else "idle"
            await safe_send_json({"type": "status", "state": state})
            return

        if streaming_check:
            last_end = sentences[-1][1]
            cut_bytes = int(last_end * 16000) * 2
            if is_server_buf:
                with server_buf_lock:
                    limit = snapshot_len if snapshot_len is not None else len(server_pcm_buffer)
                    del server_pcm_buffer[:min(limit, cut_bytes)]
            elif stream_audio is not None:
                del stream_audio[:cut_bytes]

        for stt_text, _ in sentences:
            req_id = uuid.uuid4().hex[:8]
            t_start = time.perf_counter()
            await safe_send_json(
                {
                    "type": "transcript",
                    "id": req_id,
                    "text": stt_text,
                    "detected_lang": detected_lang,
                    "stt_ms": stt_ms,
                }
            )

            await safe_send_json({"type": "status", "state": "translate", "id": req_id})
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
                await safe_send_json(
                    {"type": "error", "message": f"Übersetzungsfehler: {exc}"}
                )
                continue

            await safe_send_json(
                {
                    "type": "translation",
                    "id": req_id,
                    "text": translated,
                    "translate_ms": translate_ms,
                }
            )

            if cfg["tts_enabled"] and translated:
                await safe_send_json({"type": "status", "state": "tts", "id": req_id})
                try:
                    t_tts0 = time.perf_counter()
                    wav_bytes, sr, used_voice = await asyncio.to_thread(
                        synthesize_wav,
                        translated,
                        cfg["voice_id"],
                    )
                    tts_ms = round((time.perf_counter() - t_tts0) * 1000)
                    total_ms = stt_ms + round((time.perf_counter() - t_start) * 1000)

                    played_on = cfg["output_mode"]
                    if played_on == "server":
                        server_player.enqueue(
                            wav_bytes,
                            device_id=cfg["output_device"],
                            channel=cfg["output_channel"],
                            speed=cfg["tts_speed"],
                        )

                    await safe_send_audio(
                        {
                            "type": "audio_meta",
                            "id": req_id,
                            "tts_ms": tts_ms,
                            "total_ms": total_ms,
                            "voice": used_voice,
                            "sample_rate": sr,
                            "played_on": played_on,
                        },
                        wav_bytes,
                    )
                except Exception as exc:
                    await safe_send_json(
                        {"type": "error", "message": f"TTS-Fehler: {exc}"}
                    )

            await safe_send_json({"type": "status", "state": "idle", "id": req_id})

    def queue_capture_event(ev: tuple) -> None:
        if capture is None:
            return
        if ev[0] == "check":
            _, allow_final = ev
            # Die nächste Prüfung nutzt den aktuellen Puffer. Eine vorgemerkte
            # Sprechpause hat Vorrang vor einer periodischen Prüfung.
            if capture_check_queue.full():
                allow_final = capture_check_queue.get_nowait() or allow_final
            capture_check_queue.put_nowait(allow_final)
        else:
            capture_queue.put_nowait(ev)

    def push_capture_event(ev: tuple) -> None:
        try:
            loop.call_soon_threadsafe(queue_capture_event, ev)
        except RuntimeError:
            pass

    def on_server_audio_block(mono_16k: np.ndarray) -> None:
        if mono_16k.size == 0:
            return
        rms = float(np.sqrt(np.mean(mono_16k * mono_16k)))
        pct = min(100, round(rms * 500))
        now = time.monotonic()

        if cfg["echo_mute"] and (server_player.is_playing or client_playing):
            if now - vad_state["last_level_emit"] >= 0.08:
                vad_state["last_level_emit"] = now
                push_capture_event(("level", pct, "Pausiert (Ausgabe läuft)"))
            return

        pcm16 = np.clip(mono_16k * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        threshold = float(cfg["vad_threshold"]) / 1000.0
        silence_limit = float(cfg["silence_ms"]) / 1000.0

        vad_label = "Warte auf Sprache…"
        if rms >= threshold:
            if not vad_state["is_speaking"]:
                vad_state["is_speaking"] = True
                vad_state["last_sentence_check"] = now
                with server_buf_lock:
                    for frame_bytes in vad_state["pre_roll"]:
                        server_pcm_buffer.extend(frame_bytes)
            with server_buf_lock:
                server_pcm_buffer.extend(pcm16)
            vad_state["last_voice_time"] = now
            vad_label = "Sprache erkannt…"

            if now - vad_state["last_sentence_check"] >= 4.0:
                vad_state["last_sentence_check"] = now
                push_capture_event(("check", False))
        else:
            vad_state["pre_roll"].append(pcm16)
            if vad_state["is_speaking"]:
                with server_buf_lock:
                    server_pcm_buffer.extend(pcm16)
                if now - vad_state["last_voice_time"] >= silence_limit:
                    vad_state["is_speaking"] = False
                    vad_state["last_sentence_check"] = now
                    vad_label = "Satzende wird geprüft…"
                    push_capture_event(("check", True))
                else:
                    vad_label = "Sprache erkannt…"

        if now - vad_state["last_level_emit"] >= 0.08 or vad_label != vad_state["last_vad_label"]:
            vad_state["last_level_emit"] = now
            vad_state["last_vad_label"] = vad_label
            push_capture_event(("level", pct, vad_label))

    async def server_capture_worker() -> None:
        while True:
            ev = await capture_queue.get()
            kind = ev[0]
            if kind == "level":
                _, pct, vad_label = ev
                try:
                    await safe_send_json(
                        {"type": "server_mic_level", "pct": pct, "vad_state": vad_label}
                    )
                except Exception:
                    pass
            elif kind == "error":
                _, msg = ev
                try:
                    await safe_send_json(
                        {"type": "error", "message": f"Server-Audio-Fehler: {msg}"}
                    )
                except Exception:
                    pass

    async def server_sentence_worker() -> None:
        # Satzprüfung, Übersetzung und TTS blockieren die Pegelmeldungen nicht.
        while (allow_final := await capture_check_queue.get()) is not None:
            with server_buf_lock:
                pcm_bytes = bytes(server_pcm_buffer)
            if pcm_bytes:
                await process_pcm(
                    pcm_bytes,
                    streaming_check=True,
                    allow_final=allow_final,
                    snapshot_len=len(pcm_bytes),
                    is_server_buf=True,
                )

    def reset_server_vad() -> None:
        vad_state["pre_roll"].clear()
        vad_state["is_speaking"] = False
        vad_state["last_voice_time"] = 0.0
        vad_state["last_sentence_check"] = 0.0
        vad_state["last_level_emit"] = 0.0
        vad_state["last_vad_label"] = ""
        with server_buf_lock:
            server_pcm_buffer.clear()

    async def start_server_capture() -> None:
        nonlocal capture, capture_worker_task, capture_check_task
        await stop_server_capture(flush=False)
        reset_server_vad()
        capture_worker_task = asyncio.create_task(server_capture_worker())
        capture_check_task = asyncio.create_task(server_sentence_worker())
        try:
            capture = await asyncio.to_thread(
                ServerAudioCapture,
                cfg["input_device"],
                int(cfg["input_channel"]),
                on_server_audio_block,
                lambda msg: push_capture_event(("error", msg)),
            )
            capture.start()
        except Exception as exc:
            await stop_server_capture(flush=False)
            await safe_send_json(
                {"type": "error", "message": f"Server-Mikrofon konnte nicht gestartet werden: {exc}"}
            )
            await safe_send_json({"type": "server_audio_stopped"})

    async def stop_server_capture(flush: bool = True) -> None:
        nonlocal capture, capture_worker_task, capture_check_task
        if capture is not None:
            cap = capture
            capture = None
            await asyncio.to_thread(cap.stop)

        tasks = []
        if capture_worker_task is not None:
            capture_worker_task.cancel()
            tasks.append(capture_worker_task)
            capture_worker_task = None
        while not capture_queue.empty():
            capture_queue.get_nowait()

        if not capture_check_queue.empty():
            capture_check_queue.get_nowait()
        if capture_check_task is not None:
            if flush and not capture_check_task.done():
                # Laufende Prüfung abschließen; der Restpuffer wird unten geprüft.
                capture_check_queue.put_nowait(None)
            else:
                capture_check_task.cancel()
            tasks.append(capture_check_task)
            capture_check_task = None
        await asyncio.gather(*tasks, return_exceptions=True)

        if flush:
            with server_buf_lock:
                pcm_bytes = bytes(server_pcm_buffer)
                server_pcm_buffer.clear()
            if pcm_bytes:
                await process_pcm(
                    pcm_bytes,
                    streaming_check=False,
                    allow_final=True,
                    is_server_buf=False,
                )
            else:
                await safe_send_json({"type": "status", "state": "idle"})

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
                    prev_in_mode = cfg["input_mode"]
                    prev_in_dev = cfg["input_device"]
                    prev_in_ch = cfg["input_channel"]

                    cfg["source_lang"] = data.get("source_lang", cfg["source_lang"])
                    cfg["target_lang"] = data.get("target_lang", cfg["target_lang"])
                    cfg["model_size"] = data.get("model_size", cfg["model_size"])
                    cfg["tts_enabled"] = bool(data.get("tts_enabled", cfg["tts_enabled"]))
                    cfg["input_mode"] = data.get("input_mode", cfg["input_mode"])
                    cfg["output_mode"] = data.get("output_mode", cfg["output_mode"])
                    cfg["input_device"] = data.get("input_device", cfg["input_device"])
                    cfg["input_channel"] = int(data.get("input_channel", cfg["input_channel"]))
                    cfg["output_device"] = data.get("output_device", cfg["output_device"])
                    cfg["output_channel"] = int(data.get("output_channel", cfg["output_channel"]))
                    cfg["tts_speed"] = float(data.get("tts_speed", cfg["tts_speed"]))
                    cfg["echo_mute"] = bool(data.get("echo_mute", cfg["echo_mute"]))
                    cfg["vad_threshold"] = int(data.get("vad_threshold", cfg["vad_threshold"]))
                    cfg["silence_ms"] = int(data.get("silence_ms", cfg["silence_ms"]))

                    requested_voice = data.get("voice_id")
                    if requested_voice:
                        cfg["voice_id"] = requested_voice
                    else:
                        cfg["voice_id"] = get_default_voice_for_lang(cfg["target_lang"])

                    if capture is not None:
                        if cfg["input_mode"] != "server":
                            await stop_server_capture(flush=True)
                        elif (
                            prev_in_mode != cfg["input_mode"]
                            or prev_in_dev != cfg["input_device"]
                            or prev_in_ch != cfg["input_channel"]
                        ):
                            await start_server_capture()

                    await safe_send_json({"type": "config_ack", "config": cfg})
                    continue

                if kind == "client_playback":
                    client_playing = bool(data.get("playing"))
                    continue

                if kind == "server_audio_start":
                    await start_server_capture()
                    continue

                if kind == "server_audio_stop":
                    await stop_server_capture(flush=True)
                    continue

                if kind == "stop_playback":
                    server_player.stop_all()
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

            await process_pcm(
                pcm_bytes or b"",
                streaming_check=streaming_check,
                allow_final=allow_final,
                is_server_buf=False,
            )

    except WebSocketDisconnect:
        pass
    finally:
        await stop_server_capture(flush=False)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
