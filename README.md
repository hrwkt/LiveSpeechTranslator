# LiveSpeechTranslator

Webbasierter Live-Sprachübersetzer (CPU-Server-fähig, ohne NVIDIA GPU).

## Features
- **Webanwendung (FastAPI + WebSocket):** Mikrofonaufnahme und Audio-Wiedergabe direkt im Browser
- **Frei wählbare Input- & Output-Sprachen:** Deutsch, Russisch, Englisch, Ukrainisch, Französisch, Spanisch, Italienisch, Polnisch, Türkisch, Niederländisch, Portugiesisch, Chinesisch (+ Auto-Erkennung beim Input)
- **Speech-to-Text:** `faster-whisper` (`int8` auf CPU, Modell `tiny`/`base`/`small` wählbar)
- **Satzweise Audio-Übersetzung:** Live-Mikrofon und Audiodateien werden an erkannten Satzenden statt nach fester Dauer aufgeteilt. Eine Sprechpause stößt nur die Satzprüfung an. Ein Rest ohne erkanntes Satzende wird nicht ausgegeben.
- **Übersetzung:** Google GTX mit MyMemory-Fallback
- **Text-to-Speech:** **Piper TTS** (lokal, ~60 MB pro Stimme) + optional **Silero TTS** (`v5_ru` 48 kHz für Russisch)

## Installation (CPU-Server / Linux)

```bash
python3 -m venv .venv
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

Danach im Browser öffnen: `http://localhost:8000` (oder `https://<server>` über einen Reverse-Proxy wie Caddy/Nginx, damit Browser auf entfernten Hosts Mikrofonzugriff erlauben).
