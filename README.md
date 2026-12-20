# LiveSpeechTranslator

Webbasierter Live-Sprachübersetzer für **Deutsch → Englisch** und **Deutsch → Russisch**. Spracherkennung und Sprachausgabe laufen lokal auf dem Server.

## Features
- **Webanwendung (FastAPI + WebSocket):** Mikrofonaufnahme und Audio-Wiedergabe wahlweise im **Browser** oder direkt über **Server-Audiogeräte** (inkl. gemischtem Betrieb)
- **Multi-Channel- & Dante-Unterstützung (Server-Audio):** Erkennung aller Server-Input- und Output-Geräte samt **Kanalauswahl** (z. B. für Dante-Karten mit `sounddevice`/PortAudio; auf Linux zusätzlich Fallback über PipeWire/PulseAudio bzw. ALSA)
- **Spracherkennung:** `faster-whisper` mit fest eingestelltem Deutsch, Beam Search und optionalen Wort-Hinweisen. Standard: `small`; alternativ `large-v3-turbo`, `base` oder `tiny`.
- **Satzweise Audio-Übersetzung:** Eine Pause stößt die Satzprüfung an, beendet aber keinen Satz. Bibelbuchnamen in Stellenangaben wie „1. Korinther 13“ und gängige Abkürzungen werden nicht am Punkt getrennt. Ein Rest ohne erkanntes Satzende wird nicht ausgegeben.
- **Übersetzung:** Google GTX, DeepL oder eine OpenAI-kompatible LLM-API, ohne automatischen Anbieterwechsel.
- **Text-to-Speech:** **Piper TTS** (lokal, ~60 MB pro Stimme) + optional **Silero TTS** (`v5_ru` 48 kHz für Russisch), einstellbare **Ausgabegeschwindigkeit** (60 %–120 %, Standard 80 %)
- **Synchron scrollender Verlauf:** Originaltext und Übersetzung laufen zeilenweise nebeneinander
- **Serverseitig gespeicherte Einstellungen:** Modell, Sprachen, Stimme, Übersetzungsoptionen, Audio-Routing und Regler bleiben nach Neuladen, Server-Neustart und auf anderen Geräten erhalten

## Voraussetzungen
- **Python 3.13**
- Für `sounddevice` (PortAudio / Dante / Multi-Channel-Server-Audio) unter Linux ggf. `libportaudio2` (ohne `sounddevice` greift auf Linux automatisch der PipeWire/PulseAudio- bzw. ALSA-Fallback).

## Installation (Linux / macOS)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Optional: Silero TTS (für russische 48-kHz-Stimmen `xenia`, `aidar`, `baya`, `eugene`)
Unter Linux ohne NVIDIA-GPU das CPU-Wheel nutzen, um CUDA-Downloads zu vermeiden:
```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install omegaconf scipy
```

## Starten

```bash
python main.py
```

Danach im Browser `http://localhost:8000` öffnen. Von anderen Geräten aus HTTPS verwenden (z. B. über Caddy/Nginx); das Browser-Mikrofon und die Eingabe von API-Schlüsseln sind bei normalem HTTP nur lokal nutzbar. Bei einem Reverse-Proxy muss Uvicorn dessen Weiterleitungsheader vertrauen (standardmäßig nur von `127.0.0.1`).

Die zuletzt übernommenen Einstellungen werden serverseitig in `data/settings.json` gespeichert und von allen Browsern verwendet. Bei gleichzeitiger Nutzung überschreibt die zuletzt gesendete Konfiguration die vorherige. API-Schlüssel werden dabei weder gespeichert noch an andere Browser übertragen.

## Übersetzungsdienst und API-Schlüssel im Browser

1. Unter **Übersetzung und Erkennungsqualität** den Dienst wählen. **Google GTX** ist ab Werk eingestellt und benötigt keinen Schlüssel.
2. Für **DeepL** oder **LLM** den jeweiligen Schlüssel in das Passwortfeld einfügen und **Schlüssel übernehmen** klicken. Die Einstellung gilt für Live-Audio, Audiodateien und den Texttest. DeepL-API-Free-Schlüssel (`:fx`) werden automatisch erkannt.
3. Ohne Häkchen bleibt der Schlüssel bis zum Neuladen oder Schließen des Tabs im Browser. **In diesem Browser merken** speichert ihn dauerhaft im lokalen Browser-Speicher, nicht verschlüsselt durch diese App. Nur auf privaten Geräten verwenden. **Schlüssel entfernen** löscht den Schlüssel für den gewählten Dienst aus dem Tab und aus dem Browser-Speicher.

Der App-Server verarbeitet den Schlüssel für API-Aufrufe, speichert Browser-Schlüssel aber nicht auf seiner Festplatte und gibt sie nicht an den Browser zurück. An den ausgewählten Dienst wird der erkannte deutsche Text gesendet, **nicht das Audio**. DeepL und LLM erhalten zusätzlich den eingestellten Übersetzungskontext und bei Audio bis zu zwei vorangegangene Sätze. DeepL nutzt nach Möglichkeit das qualitätsoptimierte Modell. Das LLM unterstützt eine Modellauswahl, kann aber weiterhin Übersetzungsfehler machen.

Optional kann der Server für den LLM-Dienst eine andere **OpenAI-kompatible Basis-URL** (`LLM_BASE_URL`) und ein Standardmodell (`LLM_MODEL`) vorgeben. `DEEPL_API_KEY` und `LLM_API_KEY` sind optionale serverseitige Alternativen zu Browser-Schlüsseln. Beispiele stehen in [`.env.example`](.env.example). Die Werte als Umgebungsvariablen exportieren, bevor `python main.py` gestartet wird. Die App hat keine Benutzeranmeldung; mit serverseitigen Schlüsseln kann jeder erreichbare Client das Kontingent nutzen. Die App nur im vertrauenswürdigen Netz betreiben oder den Zugriff am Reverse-Proxy absichern.

## Einstellungen für Predigten

- **Entwicklungs-PC:** Mit `small` beginnen. **Mac Studio M1:** `large-v3-turbo` mit einer typischen Aufnahme testen und Erkennungsqualität und Verzögerung mit `small` vergleichen. Die Modelle laufen auch auf dem Mac über die CPU (kein Metal); sie werden bei der ersten Nutzung heruntergeladen, wenn sie noch nicht im Cache sind.
- Im Feld **Whisper-Hinweise** vor dem Start seltene Eigennamen oder das gerade verwendete Bibelbuch ergänzen. Sie dienen der Erkennung als Hinweise, nicht als Vorlage. Der erkannte Vers wird nicht automatisch durch den Text einer bestimmten Bibelausgabe ersetzt.
- Für Russisch zunächst **DeepL** testen. Mit dem Texttest lässt sich die Übersetzung unabhängig von der Spracherkennung vergleichen.

## Tests

```bash
python -m unittest discover -s testing
```
