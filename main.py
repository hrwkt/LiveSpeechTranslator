"""Web-Server (FastAPI + WebSocket) für LiveSpeechTranslator."""

import asyncio
import base64
from collections import deque
import json
import logging
from decimal import Decimal
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field, ValidationError
from starlette.requests import HTTPConnection

from audio_io import ServerAudioCapture, list_audio_devices, server_player
from languages import (
    SOURCE_LANGUAGE, TARGET_LANGUAGES, VOICE_MAP,
    WHISPER_MODELS, WHISPER_MODEL_IDS, TargetLanguage,
)
from guardrail import MODEL as AGENT_MODEL, Glossary, GuardrailController, Review, parse_glossary
from live_metrics import CaptureTimeline, CostLedger
from offline_mt import OfflineTranslationProvider
from pipeline import FinalChunkTranslator, monotonic_ms
from stt_providers import build_stt_provider
from sentences import completed_sentences, split_final_text
from settings import AppSettings, SettingsStore, pipeline_config
from stt import MAX_STT_CONTEXT_CHARS, build_stt_prompt, transcribe_pcm16
from translate import TranslationError, TranslationOptions, requested_llm_model, translate_text
from translation_providers import OpenRouterTranslationProvider
from tts import (
    SILERO_AVAILABLE,
    get_voices_for_client,
    synthesize_wav,
)
from tts_output import TTSOutputJob, TTSOutputQueues
from tts_providers import build_tts_provider

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
settings_store = SettingsStore(BASE_DIR / "data" / "settings.json")

app = FastAPI(title="LiveSpeechTranslator", version="2.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

PROVIDER_NAMES = {"google": "Google GTX", "deepl": "DeepL", "llm": "LLM", "openrouter": "OpenRouter (Predigt)"}
LOOPBACK_HOSTS = {"127.0.0.1", "::1"}
logger = logging.getLogger("uvicorn.error.live.guardrail")


def glossary_source():
    path = pipeline_config.stt.glossary_path
    return path.read_text(encoding="utf-8") if path else "{}\n"


def glossary_payload():
    source = glossary_source()
    return {"yaml": source, "bible_books": parse_glossary(source).bibelbuecher}


@app.get("/api/glossary")
async def get_glossary():
    return await asyncio.to_thread(glossary_payload)


def accepts_browser_key(connection: HTTPConnection) -> bool:
    return connection.url.scheme in {"https", "wss"} or (
        connection.url.hostname in LOOPBACK_HOSTS | {"localhost"}
        and connection.client is not None
        and connection.client.host in LOOPBACK_HOSTS
    )


@app.exception_handler(RequestValidationError)
async def request_validation_error(_request: Request, exc: RequestValidationError):
    # Pydantic may include the full submitted object (and its API key) as input.
    return JSONResponse(status_code=422, content={"detail": [
        {name: error[name] for name in ("loc", "msg", "type")} for error in exc.errors()
    ]})


def resolve_voice(voice_id: str | None, lang: TargetLanguage) -> str:
    if voice_id and VOICE_MAP.get(voice_id, {}).get("lang") == lang:
        return voice_id
    return pipeline_config.tts.voices[lang]


def current_settings() -> AppSettings:
    settings = settings_store.get()
    settings.voice_id = resolve_voice(settings.voice_id, settings.target_lang)
    return settings


class TtsTestRequest(BaseModel):
    text: str = "Привет! Это тест русской речи."
    voice_id: str | None = None
    lang: TargetLanguage = "ru"
    output_mode: str = "browser"
    output_device: str | None = None
    output_channel: int = 0
    tts_speed: float = 1.0


class TextTranslateRequest(BaseModel):
    text: str
    source_lang: Literal["de"] = SOURCE_LANGUAGE
    target_lang: TargetLanguage = "ru"
    translation: TranslationOptions = Field(default_factory=TranslationOptions)
    voice_id: str | None = None
    tts_enabled: bool = True
    output_mode: str = "browser"
    output_device: str | None = None
    output_channel: int = 0
    tts_speed: float = 1.0


class ServerPlayRequest(BaseModel):
    audio_wav_base64: str
    target_lang: TargetLanguage = "ru"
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
        "target_languages": [
            {"code": code, "name": name} for code, name in TARGET_LANGUAGES.items()
        ],
        "translation_providers": PROVIDER_NAMES,
        "voices": get_voices_for_client(),
        "whisper_models": WHISPER_MODELS,
        "max_stt_context_chars": MAX_STT_CONTEXT_CHARS,
        "silero_available": SILERO_AVAILABLE,
        "cpu_count": os.cpu_count() or 1,
        "audio_devices": devices,
        "defaults": current_settings().model_dump(),
        "cloud_stt_configured": pipeline_config.stt.cloud is not None,
        "mic_gain": pipeline_config.mic_gain,
    }


@app.post("/api/tts-test")
async def tts_test(req: TtsTestRequest):
    voice_id = resolve_voice(req.voice_id, req.lang)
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
                target_lang=req.lang,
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


def openrouter_provider() -> OpenRouterTranslationProvider:
    return OpenRouterTranslationProvider(pipeline_config.translation, pipeline_config.openrouter_api_key)


@app.post("/api/translate-text")
async def api_translate_text(req: TextTranslateRequest, request: Request):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text darf nicht leer sein.")
    if req.translation.api_key and not accepts_browser_key(request):
        raise HTTPException(status_code=400, detail="API-Schlüssel nur über HTTPS oder localhost übermitteln.")

    t0 = time.perf_counter()
    try:
        if req.translation.provider == "openrouter":
            result = await openrouter_provider().translate(text, source_lang=req.source_lang, target_lang=req.target_lang)
            translated = result.translated_text
        else:
            translated = await asyncio.to_thread(
                translate_text, text, req.source_lang, req.target_lang, options=req.translation,
            )
    except TranslationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    except Exception:
        raise HTTPException(status_code=502, detail="Unerwarteter Übersetzungsfehler.") from None
    translate_ms = round((time.perf_counter() - t0) * 1000)

    audio_b64 = None
    tts_ms = 0
    tts_error = None
    used_voice = None
    if req.tts_enabled and translated:
        voice_id = resolve_voice(req.voice_id, req.target_lang)
        t1 = time.perf_counter()
        try:
            wav_bytes, _, used_voice = await asyncio.to_thread(
                synthesize_wav, translated, voice_id
            )
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        except Exception as exc:
            # Die bereits erzeugte Übersetzung bleibt auch ohne Audio verwendbar.
            tts_error = str(exc) or exc.__class__.__name__
        tts_ms = round((time.perf_counter() - t1) * 1000)

        if req.output_mode == "server" and tts_error is None:
            server_player.enqueue(
                wav_bytes,
                device_id=req.output_device,
                channel=req.output_channel,
                speed=req.tts_speed,
                target_lang=req.target_lang,
            )

    return {
        "source_text": text,
        "translated_text": translated,
        "provider": req.translation.provider,
        "translate_ms": translate_ms,
        "tts_ms": tts_ms,
        "tts_error": tts_error,
        "used_voice": used_voice,
        "audio_wav_base64": audio_b64,
        "played_on": req.output_mode if (req.tts_enabled and translated and not tts_error) else None,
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
        target_lang=req.target_lang,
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

    saved_settings = current_settings()
    translation_options = saved_settings.translation
    preceding_sentences: deque[str] = deque(maxlen=pipeline_config.max_context_sentences)
    session_id = uuid.uuid4().hex
    final_translation = FinalChunkTranslator(pipeline_config.max_context_sentences)
    router: OpenRouterTranslationProvider | None = None
    cfg = saved_settings.model_dump(exclude={"translation"})
    glossary = trusted_glossary = await asyncio.to_thread(lambda: parse_glossary(glossary_source()))
    stream_times, server_times = CaptureTimeline(), CaptureTimeline()
    client_stamp = None
    revision = 0
    tuning = (cfg["silence_ms"], pipeline_config.mic_gain)
    agent = None
    cloud_stt = None
    offline = OfflineTranslationProvider()
    ledger = CostLedger(pipeline_config.usd_to_eur)
    metrics_lock = asyncio.Lock()

    async def usage(stage, model, cost):
        async with metrics_lock:
            ledger.record(stage, model, cost)
            await safe_send_json({"type": "session_costs", "session_id": session_id, **ledger.snapshot()})

    async def latency(kind, captured, **meta):
        if captured is not None:
            await safe_send_json({"type": "output_latency", "kind": kind,
                                  "ms": max(0, round(monotonic_ms() - captured)), **meta})

    async def report_review(review, reasons, correction, suggested, n, last_tuned):
        nonlocal tuning
        if review.revision != revision:
            return
        config = pipeline_config.agent
        changes = [correction] if correction else []
        values = list(tuning)
        for i, (field, minimum, maximum, step) in enumerate((
            ("vad_silence_ms", config.vad_min_ms, config.vad_max_ms, 50),
            ("mic_gain", config.mic_gain_min, config.mic_gain_max, 0.05),
        )):
            if field not in suggested:
                continue
            new, reason = suggested[field]
            old = values[i]
            if (old != review.tuning[i] or not minimum <= new <= maximum or old == new
                    or abs(new - old) > step + 1e-9):
                continue
            action = "suggestion"
            if config.tuning == "auto" and n - last_tuned.get(field, -config.cooldown_sentences) >= config.cooldown_sentences:
                values[i] = new
                last_tuned[field] = n
                action = "applied"
            changes.append({"field": field, "old": old, "new": new, "action": action, "reason": reason})
        tuning = tuple(values)
        event = {"type": "agent_review", "actor": AGENT_MODEL, "session_id": session_id,
                 "chunk_id": review.chunk_id, "reasons": reasons, "changes": changes}
        logger.info("Guardrail %s", json.dumps(event, ensure_ascii=False))
        await safe_send_json(event)
        await usage("agent", AGENT_MODEL, Decimal(0))

    async def start_session():
        nonlocal agent, session_id, ledger, client_stamp, stream_times, tuning, revision
        if agent is not None:
            await agent.close()
        session_id = uuid.uuid4().hex
        ledger = CostLedger(pipeline_config.usd_to_eur)
        tuning = (cfg["silence_ms"], pipeline_config.mic_gain)
        revision += 1
        client_stamp = None
        stream_times = CaptureTimeline()
        preceding_sentences.clear()
        final_translation.context.clear()
        agent = GuardrailController(pipeline_config.agent, report_review)
        await safe_send_json({"type": "session_start", "session_id": session_id, "mic_gain": tuning[1],
                              "vad_silence_ms": tuning[0], "usd_to_eur": str(ledger.rate)})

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

    async def on_tts_audio(job, result, started_ms: int, done_ms: int) -> None:
        meta = job.metadata
        req_id = meta["req_id"]
        if meta["session_id"] != session_id:
            return
        await usage("tts", result.model_name, result.cost_usd)
        if meta["session_id"] != session_id or not cfg["tts_enabled"]:
            return
        await safe_send_json({
            "type": "telemetry", "stage": "tts", "session_id": session_id, "chunk_id": req_id,
            "target_lang": job.target_lang, "t_tts_done_ms": done_ms,
            "cost_usd_tts": str(result.cost_usd), "model_name": result.model_name,
        })
        played_on = meta["output_mode"]
        if played_on == "server":
            def on_started():
                capture_ms = meta["capture_ms"]
                if capture_ms is not None:
                    elapsed = max(0, round(monotonic_ms() - capture_ms))

                    async def notify():
                        if meta["session_id"] == session_id:
                            await safe_send_json({"type": "output_latency", "kind": "audio", "ms": elapsed,
                                                  "session_id": session_id, "chunk_id": req_id,
                                                  "approximate": meta["client_capture_ms"] is not None})

                    if not loop.is_closed():
                        asyncio.run_coroutine_threadsafe(notify(), loop)

            server_player.enqueue(
                result.audio_wav,
                device_id=meta["output_device"],
                channel=meta["output_channel"],
                speed=meta["tts_speed"],
                target_lang=job.target_lang, on_started=on_started,
            )
        await safe_send_audio({
            "type": "audio_meta", "id": req_id, "target_lang": job.target_lang,
            "tts_ms": done_ms - started_ms,
            "client_capture_ms": meta["client_capture_ms"],
            "capture_to_audio_send_ms": (None if meta["capture_ms"] is None
                                         else max(0, round(monotonic_ms() - meta["capture_ms"]))),
            "session_id": meta["session_id"],
            "voice": result.used_voice_id or result.model_name,
            "sample_rate": result.sample_rate,
            "played_on": played_on,
        }, result.audio_wav)

    async def on_tts_error(job, exc: Exception) -> None:
        if job.metadata["session_id"] != session_id:
            return
        message = str(exc) or exc.__class__.__name__
        req_id = job.metadata["req_id"]
        await safe_send_json({
            "type": "telemetry", "stage": "tts", "session_id": session_id, "chunk_id": req_id,
            "target_lang": job.target_lang, "t_tts_done_ms": None, "cost_usd_tts": "0",
            "tts_error": message,
        })
        await safe_send_json({"type": "error", "message": f"TTS-Fehler: {message}"})

    tts_outputs = TTSOutputQueues(on_tts_audio, on_tts_error)

    def enqueue_tts(text: str, settings: dict, *, req_id: str, capture_ms, client_capture_ms) -> None:
        lang = settings["target_lang"]
        provider = build_tts_provider(
            pipeline_config.tts,
            voice_overrides={lang: settings["voice_id"]},
            synthesizer=synthesize_wav,
        )
        tts_outputs.enqueue(TTSOutputJob(
            provider=provider, text=text, target_lang=lang, mode=pipeline_config.tts.mode,
            metadata={
                "req_id": req_id, "session_id": session_id, "capture_ms": capture_ms,
                "client_capture_ms": client_capture_ms,
                "output_mode": settings["output_mode"], "output_device": settings["output_device"],
                "output_channel": settings["output_channel"], "tts_speed": settings["tts_speed"],
            },
        ))

    async def process_pcm(
        pcm_bytes: bytes,
        *,
        streaming_check: bool,
        allow_final: bool,
        snapshot_len: int | None = None,
        is_server_buf: bool = False,
    ) -> None:
        nonlocal router, cloud_stt
        if not pcm_bytes:
            await safe_send_json({"type": "status", "state": "idle"})
            return

        # Server capture can receive settings changes while a batch is running.
        settings = cfg.copy()
        options = translation_options
        mode = settings["live_backend"]
        stt_cfg = pipeline_config.stt
        use_cloud = mode != "local" and stt_cfg.cloud is not None and (mode == "cloud" or stt_cfg.provider == "cloud")
        if use_cloud and not allow_final and len(pcm_bytes) < pipeline_config.max_segment_ms * 32:
            return  # Cloud-STT hat keine Live-Wortzeiten; bis zur Pause/Längengrenze warten.
        timeline = server_times if is_server_buf else stream_times
        captured = CaptureTimeline()
        if is_server_buf:
            with server_buf_lock:
                captured.spans.extend(timeline.spans)
        else:
            captured.spans.extend(timeline.spans)
        capture_start = captured.at()

        def consume(size):
            if not streaming_check or not size:
                return
            if is_server_buf:
                with server_buf_lock:
                    size = min(snapshot_len or len(server_pcm_buffer), size)
                    del server_pcm_buffer[:size]
                    timeline.consume(size)
            elif stream_audio is not None:
                del stream_audio[:size]
                timeline.consume(size)

        review_glossary = glossary
        review_revision = revision
        t_stt0 = time.perf_counter()
        await safe_send_json({"type": "status", "state": "stt"})
        confidence = None
        detected_lang = settings["source_lang"]
        model = f"faster-whisper/{settings['model_size']}"
        cost = Decimal(len(pcm_bytes)) / 32000 * stt_cfg.local.cost_usd_per_second
        prompt = build_stt_prompt(review_glossary.terms, priority=settings["stt_context"])
        # Ältere WebSocket-Clients ohne Live-Sprachauswahl behalten ihre Whisper-Hinweise.
        if (review_glossary is trusted_glossary and mode == "configured" and not use_cloud
                and settings["live_targets"] is None):
            prompt = settings["stt_context"]
        try:
            if use_cloud:
                model = f"Cloud-STT/{stt_cfg.cloud.model}"
                if cloud_stt is None:
                    cloud_stt = build_stt_provider(stt_cfg.model_copy(update={
                        "provider": "cloud", "glossary_path": None,
                        "local": stt_cfg.local.model_copy(update={"model": settings["model_size"]}),
                    }), prompt=prompt)
                result = await cloud_stt.transcribe(pcm_bytes, source_lang=detected_lang)
                backend = "Cloud-STT" if result.provider != "local" else "faster-whisper"
                model, cost = f"{backend}/{result.model_name}", result.cost_usd
                if backend == "Cloud-STT" and "cost_usd_per_second" not in stt_cfg.cloud.model_fields_set:
                    cost = None
                for attempt in result.unpriced_attempts:
                    await usage("stt", f"Cloud-STT/{attempt}", None)
                confidence, logprob = result.confidence, result.avg_logprob
                sentences = [(text, None) for text in split_final_text(result.source_text_final or "")]
            else:
                words, detected_lang = await asyncio.to_thread(
                    transcribe_pcm16, pcm_bytes, settings["source_lang"], settings["model_size"], context=prompt,
                )
                logprob = getattr(words, "avg_logprob", None)
                sentences = completed_sentences(words, allow_final=allow_final)
        except Exception as exc:
            if use_cloud:
                # Nach den Provider-Retries denselben Block nicht erneut (ggf. kostenpflichtig) senden.
                consume(len(pcm_bytes))
                for _ in range(max(1, getattr(exc, "attempts", 0))):
                    await usage("stt", model, None)
            await safe_send_json({"type": "error", "message": f"STT-Fehler: {exc}"})
            return
        stt_ms = round((time.perf_counter() - t_stt0) * 1000)
        await usage("stt", model, cost)

        # Zeitstempel vor dem Entfernen der verarbeiteten PCM-Spanne auflösen.
        items = []
        offset = 0
        for text, end in sentences:
            end_offset = len(pcm_bytes) if end is None else min(len(pcm_bytes), int(end * 16000) * 2)
            timestamp = capture_start if end is None else captured.at(offset)
            items.append((text, timestamp, pcm_bytes[offset:min(end_offset, offset + 64000)]))
            if end is not None:
                offset = end_offset

        consume(len(pcm_bytes) if use_cloud else offset)

        if not items:
            await safe_send_json({"type": "status", "state": "waiting_sentence" if streaming_check else "idle"})
            return

        targets = settings["live_targets"]
        if targets is None:
            targets = pipeline_config.target_languages if options.provider == "openrouter" or mode != "configured" else (settings["target_lang"],)
        primary = settings["target_lang"] if settings["target_lang"] in targets else next(iter(targets), None)
        for index, (stt_text, (capture_ms, client_capture_ms), sample) in enumerate(items):
            req_id = uuid.uuid4().hex
            output = {"id": req_id, "session_id": session_id, "client_capture_ms": client_capture_ms}
            await safe_send_json({"type": "transcript", "text": stt_text, "detected_lang": detected_lang,
                                  "stt_ms": stt_ms, **output})
            if client_capture_ms is None:
                await latency("text", capture_ms, session_id=session_id, chunk_id=req_id)
            if agent is not None:
                at_pause = allow_final and streaming_check and index == len(items) - 1
                agent.submit(Review(req_id, stt_text, confidence, logprob, sample, at_pause,
                                    tuning, review_glossary, review_revision))

            if targets:
                await safe_send_json({"type": "status", "state": "translate", "id": req_id})
            translations = {}

            async def emit_translation(lang, text, provider, elapsed):
                translations[lang] = text
                await safe_send_json({"type": "translation", "text": text, "provider": provider,
                                      "target_lang": lang, "translate_ms": elapsed, **output})
                if client_capture_ms is None:
                    await latency("text", capture_ms, session_id=session_id, chunk_id=req_id, target_lang=lang)

            if targets and (options.provider == "openrouter" or mode == "local"):
                provider = offline if mode == "local" else router
                if provider is None:
                    provider = router = openrouter_provider()
                outcomes = await final_translation.translate(
                    provider, stt_text, source_lang=settings["source_lang"], target_languages=targets,
                )
                for lang, outcome in outcomes.items():
                    result = outcome.result
                    if mode == "local":
                        model_name = result.model_name if result else f"Argos Translate/de-{lang}"
                    else:
                        model_name = f"OpenRouter/{result.model_name if result else pipeline_config.translation.models.get(lang, lang)}"
                    await usage(f"mt-{lang}", model_name,
                                result.cost_usd if result and result.mt_cost_source != "unavailable" else None)
                    await safe_send_json({
                        "type": "telemetry", "stage": "mt", "session_id": session_id, "chunk_id": req_id,
                        "target_lang": lang, "translation_error": outcome.error,
                        "model_name": result.model_name if result else None,
                        "cost_usd_mt": str(result.cost_usd) if result and result.mt_cost_source != "unavailable" else None,
                        **(result.telemetry_fields(json_mode=True) if result else {}),
                        "mt_latency_ms": outcome.latency_ms,
                    })
                    if result is None:
                        await safe_send_json({"type": "error", "message": f"{lang.upper()}: {outcome.error}"})
                    else:
                        await emit_translation(lang, result.translated_text, "argos" if mode == "local" else options.provider,
                                               outcome.latency_ms)
            elif targets:
                preceding_text = " ".join(preceding_sentences)
                preceding_sentences.append(stt_text[-500:])

                async def legacy(lang):
                    start = monotonic_ms()
                    text = None
                    try:
                        text = await asyncio.to_thread(
                            translate_text, stt_text, settings["source_lang"], lang,
                            options=options, preceding_text=preceding_text,
                        )
                    except TranslationError as exc:
                        await safe_send_json({"type": "error", "message": f"{lang.upper()}: {exc}"})
                    except Exception:
                        await safe_send_json({"type": "error", "message": f"{lang.upper()}: Unerwarteter Übersetzungsfehler."})
                    model = PROVIDER_NAMES[options.provider]
                    if options.provider == "llm":
                        model += f"/{requested_llm_model(options)}"
                    await usage(f"mt-{lang}", model, Decimal(0) if options.provider == "google" and text else None)
                    if text:
                        await emit_translation(lang, text, options.provider, monotonic_ms() - start)

                await asyncio.gather(*(legacy(lang) for lang in targets))

            if settings["tts_enabled"] and primary in translations:
                await safe_send_json({"type": "status", "state": "tts", "id": req_id})
                enqueue_tts(translations[primary], {**settings, "target_lang": primary,
                            "voice_id": resolve_voice(settings["voice_id"], primary)}, req_id=req_id,
                            capture_ms=capture_ms, client_capture_ms=client_capture_ms)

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

    def on_server_audio_block(mono_16k: np.ndarray, first_sample_ns: int | None = None) -> None:
        if mono_16k.size == 0:
            return
        silence_ms, gain = tuning
        if gain != 1.0:
            mono_16k = mono_16k * gain
        first_ms = (first_sample_ns / 1e6 if first_sample_ns is not None
                    else monotonic_ms() - mono_16k.size / 16)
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
        silence_limit = silence_ms / 1000.0

        def append_frame(frame, timestamp):
            server_pcm_buffer.extend(frame)
            server_times.append(len(frame), timestamp)

        vad_label = "Warte auf Sprache…"
        if rms >= threshold:
            if not vad_state["is_speaking"]:
                vad_state["is_speaking"] = True
                vad_state["last_sentence_check"] = now
                with server_buf_lock:
                    for frame_bytes, timestamp in vad_state["pre_roll"]:
                        append_frame(frame_bytes, timestamp)
                    vad_state["pre_roll"].clear()
            with server_buf_lock:
                append_frame(pcm16, first_ms)
            vad_state["last_voice_time"] = now
            vad_label = "Sprache erkannt…"

            if now - vad_state["last_sentence_check"] >= 4.0:
                vad_state["last_sentence_check"] = now
                push_capture_event(("check", False))
        else:
            if not vad_state["is_speaking"]:
                vad_state["pre_roll"].append((pcm16, first_ms))
            if vad_state["is_speaking"]:
                with server_buf_lock:
                    append_frame(pcm16, first_ms)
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
            server_times.spans.clear()

    async def start_server_capture() -> None:
        nonlocal capture, capture_worker_task, capture_check_task
        await stop_server_capture(flush=False)
        reset_server_vad()
        await start_session()
        capture_worker_task = asyncio.create_task(server_capture_worker())
        capture_check_task = asyncio.create_task(server_sentence_worker())
        try:
            capture = await asyncio.to_thread(
                ServerAudioCapture,
                cfg["input_device"],
                int(cfg["input_channel"]),
                None,
                lambda msg: push_capture_event(("error", msg)),
                on_timed_block=on_server_audio_block,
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
                    is_server_buf=True,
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
                try:
                    data = json.loads(message["text"])
                except ValueError:
                    data = None
                if not isinstance(data, dict):
                    await safe_send_json({"type": "error", "message": "Ungültige WebSocket-Nachricht."})
                    continue
                kind = data.get("type")
                if kind == "glossary":
                    try:
                        yaml_text = data.get("yaml")
                        if not isinstance(yaml_text, str) or len(yaml_text) > 16384:
                            raise ValueError
                        updated = await asyncio.to_thread(parse_glossary, yaml_text)
                        if updated.korrekturen.items() - trusted_glossary.korrekturen.items():
                            raise ValueError
                    except Exception:
                        await safe_send_json({"type": "error", "message": "Ungültiges Glossar. Korrekturregeln nur serverseitig freigeben."})
                        continue
                    glossary = updated
                    cloud_stt = None
                    revision += 1
                    await safe_send_json({"type": "glossary_ack"})
                    continue
                if kind == "audio_clock" and stream_audio is not None:
                    stamp, age = data.get("client_capture_ms"), data.get("age_ms")
                    client_stamp = ((stamp, monotonic_ms() - age) if
                                    type(stamp) in (int, float) and 0 <= stamp <= 1e12 and
                                    type(age) in (int, float) and 0 <= age <= 60000 else None)
                    continue
                if kind == "config":
                    target_lang = data.get("target_lang", cfg["target_lang"])
                    model_size = data.get("model_size", cfg["model_size"])
                    stt_context = data.get("stt_context", cfg["stt_context"])
                    if data.get("source_lang", SOURCE_LANGUAGE) != SOURCE_LANGUAGE or (
                        not isinstance(target_lang, str) or target_lang not in TARGET_LANGUAGES
                    ):
                        await safe_send_json({"type": "error", "message": "Nur Deutsch → Englisch oder Russisch verfügbar."})
                        continue
                    if not isinstance(model_size, str) or model_size not in WHISPER_MODEL_IDS or (
                        not isinstance(stt_context, str) or len(stt_context) > MAX_STT_CONTEXT_CHARS
                    ):
                        await safe_send_json({"type": "error", "message": "Ungültige Whisper-Einstellungen."})
                        continue
                    targets = data.get("live_targets", cfg["live_targets"])
                    backend = data.get("live_backend", cfg["live_backend"])
                    if (targets is not None and (not isinstance(targets, (list, tuple)) or len(targets) > 2
                            or any(lang not in ("ru", "en") for lang in targets) or len(set(targets)) != len(targets))
                            or backend not in ("configured", "local", "cloud")):
                        await safe_send_json({"type": "error", "message": "Ungültige Live-Zielsprachen oder Backend-Auswahl."})
                        continue
                    if "translation" in data:
                        try:
                            new_options = TranslationOptions.model_validate(data["translation"])
                        except ValidationError:
                            await safe_send_json({"type": "error", "message": "Ungültige Übersetzungseinstellungen."})
                            continue
                        if new_options.api_key and not accepts_browser_key(websocket):
                            await safe_send_json({"type": "error", "message": "API-Schlüssel nur über HTTPS oder localhost übermitteln."})
                            continue
                        translation_options = new_options

                    prev_in_mode = cfg["input_mode"]
                    prev_in_dev = cfg["input_device"]
                    prev_in_ch = cfg["input_channel"]

                    cfg["target_lang"] = target_lang
                    cfg["live_targets"] = targets
                    cfg["live_backend"] = backend
                    if model_size != cfg["model_size"] or stt_context != cfg["stt_context"]:
                        cloud_stt = None
                    cfg["model_size"] = model_size
                    cfg["stt_context"] = stt_context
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
                    silence = max(350, min(2500, int(data.get("silence_ms", cfg["silence_ms"]))))
                    if silence != cfg["silence_ms"]:
                        revision += 1
                        tuning = (silence, tuning[1])
                    cfg["silence_ms"] = silence

                    requested_voice = data.get("voice_id")
                    cfg["voice_id"] = resolve_voice(
                        requested_voice if isinstance(requested_voice, str) else None, target_lang,
                    )

                    try:
                        settings_store.save(AppSettings.model_validate({
                            **cfg, "translation": translation_options,
                        }))
                    except (OSError, ValidationError):
                        await safe_send_json({
                            "type": "error",
                            "message": "Einstellungen konnten nicht auf dem Server gespeichert werden.",
                        })

                    if capture is not None:
                        if cfg["input_mode"] != "server":
                            await stop_server_capture(flush=True)
                        elif (
                            prev_in_mode != cfg["input_mode"]
                            or prev_in_dev != cfg["input_device"]
                            or prev_in_ch != cfg["input_channel"]
                        ):
                            await start_server_capture()

                    await safe_send_json({
                        "type": "config_ack",
                        "config": {**cfg, "translation": translation_options.model_dump(exclude={"api_key"})},
                        "vad_silence_ms": tuning[0], "mic_gain": tuning[1],
                    })
                    continue

                if kind == "client_playback":
                    client_playing = bool(data.get("playing"))
                    continue

                if kind == "server_audio_start":
                    stream_audio = None
                    await start_server_capture()
                    continue

                if kind == "server_audio_stop":
                    await stop_server_capture(flush=True)
                    continue

                if kind == "stop_playback":
                    server_player.stop_all()
                    continue

                if kind == "audio_start":
                    if capture is not None:
                        await stop_server_capture(flush=False)
                    await start_session()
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
                if len(pcm_bytes) % 2:
                    await safe_send_json({"type": "error", "message": "Ungültiges PCM16."})
                    client_stamp = None
                    continue
                client, capture_at = client_stamp or (None, monotonic_ms() - len(pcm_bytes) / 32)
                stream_times.append(len(pcm_bytes), capture_at, client)
                client_stamp = None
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
        if agent is not None:
            await agent.close()
        await tts_outputs.aclose()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
