"""CLI zum Prüfen des VAD-Eingabepfads, ohne STT, Übersetzung oder TTS."""

import argparse
from contextlib import closing
import os
from pathlib import Path
import signal
import sys

from audio_capture import AudioCaptureSession, CapturedSegment, microphone_blocks, wav_blocks
from audio_io import list_audio_devices
from pipeline_config import CONFIG_PATH, CaptureConfig, load_pipeline_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path, help="Lokale WAV-Datei")
    source.add_argument("--mic", action="store_true", help="Server-Mikrofon aufnehmen (Stopp mit Strg+C)")
    source.add_argument("--list-devices", action="store_true", help="Verfügbare Mikrofone anzeigen")
    parser.add_argument("--device", help="Input-Geräte-ID; Standard: Systemvorgabe")
    parser.add_argument("--channel", type=int, default=1, help="Mikrofonkanal (1-basiert, 0 = Mix)")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Pfad zur config.yaml")
    parser.add_argument("--vad-silence-ms", type=int)
    parser.add_argument("--mic-gain", type=float)
    parser.add_argument("--min-segment-ms", type=int)
    parser.add_argument("--max-segment-ms", type=int)
    parser.add_argument("--ring-size", type=int, default=50, help="Anzahl temporärer WAVs (Standard: 50)")
    parser.add_argument("--inspect", action="store_true", help="Vor dem Löschen der WAVs auf Enter warten")
    return parser.parse_args()


def show_segment(segment: CapturedSegment) -> None:
    event = segment.event
    print(f"{event.chunk_id}  t_capture_ms={event.t_capture_ms}  "
          f"Dauer={segment.duration_ms:g} ms  {event.audio_ref_path}", flush=True)


def main() -> int:
    args = parse_args()
    if args.list_devices:
        devices = list_audio_devices()
        for device in devices["inputs"]:
            print(f"{device['id']}  {device['name']} ({device['channels']} Kanäle)")
        if not devices["inputs"]:
            print(devices["error"] or "Keine Eingabegeräte gefunden.", file=sys.stderr)
            return 1
        return 0

    overrides = {name: getattr(args, name) for name in CaptureConfig.model_fields
                 if getattr(args, name) is not None}
    reload_config = False

    def request_reload(*_args):
        nonlocal reload_config
        reload_config = True

    def terminate(*_args):
        raise SystemExit(143)  # Context Manager räumen auch bei SIGTERM auf.

    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, request_reload)
    signal.signal(signal.SIGTERM, terminate)
    try:
        config = load_pipeline_config(args.config)
        capture_config = CaptureConfig.model_validate(config.capture_config().model_dump() | overrides)
        source = wav_blocks(args.wav) if args.wav else microphone_blocks(args.device, args.channel)
        count = 0
        with AudioCaptureSession(
            target_lang=config.target_languages[0], config=capture_config, ring_size=args.ring_size,
        ) as session, closing(source) as blocks:
            print(f"Sitzung {session.session_id} (PID {os.getpid()}) | Ringpuffer: {session.directory}", flush=True)
            try:
                for samples, t_ns in blocks:
                    if reload_config:
                        reload_config = False
                        try:
                            updated = load_pipeline_config(args.config).capture_config().model_dump()
                            session.configure(**(updated | overrides))
                            print("Audio-Parameter aktualisiert.", flush=True)
                        except (ValueError, OSError) as exc:
                            print(f"Konfiguration unverändert: {exc}", file=sys.stderr)
                    for segment in session.feed(samples, t_first_sample_ns=t_ns):
                        show_segment(segment)
                        count += 1
            except KeyboardInterrupt:
                blocks.close()
            for segment in session.finish():
                show_segment(segment)
                count += 1
            print(f"{count} Segmente erkannt, {len(session.retained_events)} im Ringpuffer.")
            if args.inspect:
                try:
                    input("Enter löscht die temporären WAV-Dateien … ")
                except (EOFError, KeyboardInterrupt):
                    pass
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Audio-Capture: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
