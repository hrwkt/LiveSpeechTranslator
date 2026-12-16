# LiveSpeechTranslator

Webbasierter Live-Sprachübersetzer (CPU-Server-fähig, ohne NVIDIA GPU).

## Features
- **Webanwendung (FastAPI + WebSocket):** Mikrofonaufnahme und Audio-Wiedergabe wahlweise im **Browser** oder direkt über **Server-Audiogeräte** (inkl. gemischtem Betrieb)
- **Multi-Channel- & Dante-Unterstützung (Server-Audio):** Erkennung aller Server-Input- und Output-Geräte samt **Kanalauswahl** (z. B. für Dante-Karten mit `sounddevice`/PortAudio; auf Linux zusätzlich Fallback über PipeWire/PulseAudio bzw. ALSA)
- **Frei wählbare Input- & Output-Sprachen:** Deutsch, Russisch, Englisch, Ukrainisch, Französisch, Spanisch, Italienisch, Polnisch, Türkisch, Niederländisch, Portugiesisch, Chinesisch (+ Auto-Erkennung beim Input)
- **Speech-to-Text:** `faster-whisper` (`int8` auf CPU, Modell `tiny`/`base`/`small` wählbar)
- **Satzweise Audio-Übersetzung:** Live-Mikrofon und Audiodateien werden an erkannten Satzenden statt nach fester Dauer aufgeteilt. Eine Sprechpause (einstellbar bis 2500 ms) stößt nur die Satzprüfung an; ein Rest ohne erkanntes Satzende wird nicht ausgegeben.
- **Übersetzung:** Google GTX mit MyMemory-Fallback
- **Text-to-Speech:** **Piper TTS** (lokal, ~60 MB pro Stimme) + optional **Silero TTS** (`v5_ru` 48 kHz für Russisch), einstellbare **Ausgabegeschwindigkeit** (60 %–120 %, Standard 80 %)
- **Synchron scrollender Verlauf:** Originaltext und Übersetzung laufen zeilenweise nebeneinander

## Voraussetzungen
- **Python 3.13**
- Für `sounddevice` (PortAudio / Dante / Multi-Channel-Server-Audio) unter Linux ggf. `libportaudio2` (ohne `sounddevice` greift auf Linux automatisch der PipeWire/PulseAudio- bzw. ALSA-Fallback).

## Installation (CPU-Server / Linux)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Optional: Silero TTS (für russische 48-kHz-Stimmen `xenia`, `aidar`, `baya`, `eugene`)
Auf Servern **ohne NVIDIA GPU** unbedingt das CPU-Wheel nutzen, um CUDA-Downloads zu vermeiden:
```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install omegaconf scipy
```

## Starten

```bash
python main.py
```

Danach im Browser öffnen: `http://localhost:8000` (oder `https://<server>` über einen Reverse-Proxy wie Caddy/Nginx, damit Browser auf entfernten Hosts Mikrofonzugriff für den Browser-Input-Modus erlauben; Server-Audio funktioniert auch ohne HTTPS).
