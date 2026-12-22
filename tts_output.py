"""Fehlerisolierende TTS-Ausgabewarteschlangen, getrennt nach Zielsprache."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from languages import TargetLanguage
from pipeline import TTSProvider, TTSResult, monotonic_ms
from tts_providers import TTSMode


@dataclass(frozen=True)
class TTSOutputJob:
    provider: TTSProvider
    text: str
    target_lang: TargetLanguage
    mode: TTSMode = "stable_voice"
    audio_ref_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)


AudioCallback = Callable[[TTSOutputJob, TTSResult, int, int], Awaitable[None]]
ErrorCallback = Callable[[TTSOutputJob, Exception], Awaitable[None]]


class TTSOutputQueues:
    """Serialisiert Jobs je Sprache; Fehler werden gemeldet und nicht weitergereicht."""

    def __init__(self, on_audio: AudioCallback, on_error: ErrorCallback) -> None:
        self.on_audio = on_audio
        self.on_error = on_error
        self._queues: dict[TargetLanguage, asyncio.Queue[TTSOutputJob | None]] = {
            "ru": asyncio.Queue(), "en": asyncio.Queue(),
        }
        self._closed = False
        self._workers = {
            lang: asyncio.create_task(self._run(lang), name=f"tts-output-{lang}")
            for lang in self._queues
        }

    def enqueue(self, job: TTSOutputJob) -> None:
        if self._closed:
            raise RuntimeError("Die TTS-Ausgabewarteschlange ist geschlossen.")
        self._queues[job.target_lang].put_nowait(job)

    async def _report_error(self, job: TTSOutputJob, exc: Exception) -> None:
        try:
            await self.on_error(job, exc)
        except Exception as callback_error:
            print(f"[TTS] Fehler-Callback fehlgeschlagen: {callback_error}")

    async def _run(self, lang: TargetLanguage) -> None:
        queue = self._queues[lang]
        while True:
            job = await queue.get()
            try:
                if job is None:
                    return
                started_ms = monotonic_ms()
                try:
                    if job.mode == "reference_prosody":
                        result = await job.provider.synthesize(
                            job.text, target_lang=lang, mode=job.mode, audio_ref_path=job.audio_ref_path,
                        )
                    else:
                        result = await job.provider.synthesize(job.text, target_lang=lang, mode="stable_voice")
                except Exception as exc:
                    await self._report_error(job, exc)
                    continue
                done_ms = monotonic_ms()
                try:
                    await self.on_audio(job, result, started_ms, done_ms)
                except Exception as exc:
                    # Eine geschlossene WebSocket-Verbindung darf die andere Queue nicht stoppen.
                    print(f"[TTS] Audio-Callback fehlgeschlagen: {exc}")
            finally:
                queue.task_done()

    async def aclose(self, *, drain: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if drain:
            await asyncio.gather(*(queue.join() for queue in self._queues.values()))
        for worker in self._workers.values():
            worker.cancel()
        await asyncio.gather(*self._workers.values(), return_exceptions=True)
