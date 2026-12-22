# LiveSpeechTranslator

Webbasierter Live-Sprachübersetzer für **Deutsch → Englisch** und **Deutsch → Russisch**. Spracherkennung und Sprachausgabe laufen lokal auf dem Server.

## Features
- **Webanwendung (FastAPI + WebSocket):** Mikrofonaufnahme und Audio-Wiedergabe wahlweise im **Browser** oder direkt über **Server-Audiogeräte** (inkl. gemischtem Betrieb)
- **Multi-Channel- & Dante-Unterstützung (Server-Audio):** Erkennung aller Server-Input- und Output-Geräte samt **Kanalauswahl** (z. B. für Dante-Karten mit `sounddevice`/PortAudio; auf Linux zusätzlich Fallback über PipeWire/PulseAudio bzw. ALSA)
- **Spracherkennung:** `faster-whisper` mit fest eingestelltem Deutsch, Beam Search und optionalen Wort-Hinweisen. Standard: `small`; alternativ `large-v3-turbo`, `base` oder `tiny`.
- **Satzweise Audio-Übersetzung:** Eine Pause stößt die Satzprüfung an, beendet aber keinen Satz. Bibelbuchnamen in Stellenangaben wie „1. Korinther 13“ und gängige Abkürzungen werden nicht am Punkt getrennt. Ein Rest ohne erkanntes Satzende wird nicht ausgegeben.
- **Übersetzung:** Google GTX, DeepL oder eine OpenAI-kompatible LLM-API, ohne automatischen Anbieterwechsel.
- **Text-to-Speech:** **Piper TTS** (lokal, ~60 MB pro Stimme) + optional **Silero TTS** (`v5_ru` 48 kHz für Russisch), feste RU-/EN-Stimmen im Modus `stable_voice`, optionaler experimenteller Prosodie-Transfer, getrennte Ausgabequeues und einstellbare **Ausgabegeschwindigkeit** (60 %–120 %, Standard 80 %). TTS-Fehler unterdrücken keine Untertitel.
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

1. Oben rechts **Einstellungen** öffnen und unter **Verarbeitung** den Dienst wählen. **Google GTX** benötigt keinen Schlüssel.
2. Unter **Zugangsdaten** den Schlüssel für **DeepL** oder **LLM** in das Passwortfeld einfügen und **Schlüssel übernehmen** klicken. Der Schlüssel gilt für Live-Audio, Audiodateien und den Texttest, wenn diese den gewählten Dienst nutzen. DeepL-API-Free-Schlüssel (`:fx`) werden automatisch erkannt.
3. Ohne Häkchen bleibt der Schlüssel bis zum Neuladen oder Schließen des Tabs im Browser. **In diesem Browser merken** speichert ihn dauerhaft im lokalen Browser-Speicher, nicht verschlüsselt durch diese App. Nur auf privaten Geräten verwenden. **Schlüssel entfernen** löscht den Schlüssel für den gewählten Dienst aus dem Tab und aus dem Browser-Speicher.

Der App-Server verarbeitet den Schlüssel für API-Aufrufe, speichert Browser-Schlüssel aber nicht auf seiner Festplatte und gibt sie nicht an den Browser zurück. Übersetzungsdienste erhalten den erkannten deutschen Text, **nicht das Audio**. Ein zusätzlich konfigurierter Cloud-STT-Dienst erhält dagegen Audiodaten. DeepL und LLM erhalten zusätzlich den eingestellten Übersetzungskontext und bei Audio standardmäßig bis zu drei vorangegangene Sätze. DeepL nutzt nach Möglichkeit das qualitätsoptimierte Modell. Das LLM unterstützt eine Modellauswahl, kann aber weiterhin Übersetzungsfehler machen.

Optional kann der Server für den LLM-Dienst eine andere **OpenAI-kompatible Basis-URL** (`LLM_BASE_URL`) und ein Standardmodell (`LLM_MODEL`) vorgeben. `DEEPL_API_KEY` und `LLM_API_KEY` sind optionale serverseitige Alternativen zu Browser-Schlüsseln. Beispiele stehen in [`.env.example`](.env.example). Die Werte als Umgebungsvariablen exportieren, bevor `python main.py` gestartet wird. Die App hat keine Benutzeranmeldung; mit serverseitigen Schlüsseln kann jeder erreichbare Client das Kontingent nutzen. Die App nur im vertrauenswürdigen Netz betreiben oder den Zugriff am Reverse-Proxy absichern.

## Live-Ansicht, Guardrail und Telemetrie

- **Live-Übersetzung starten/stoppen** öffnet bzw. beendet die Aufnahme einer Predigt. Russisch und Englisch lassen sich einzeln abschalten; Deutsch bleibt sichtbar. Im TTS-Modus wird nur die bevorzugte aktive Zielsprache vorgelesen (sonst die erste aktive). Nach Stop kann die bereits eingereihte Ausgabe noch auslaufen; ein neuer Start setzt die Messwerte zurück.
- **Lokal (offline)** verwendet faster-whisper, optional **Argos Translate** für MT und die lokalen Stimmen. Für Offline-MT müssen Argos und passende lokale Sprachpakete bereits vorhanden sein; fehlende Pakete werden gemeldet, nicht durch einen Cloud-Dienst ersetzt. Für den Offline-Betrieb auch Whisper- und TTS-Modelle vorab lokal bereithalten. Für reinen deutschen Text beide Zielsprachen ausschalten.
- **Cloud** verwendet den gewählten Übersetzungsdienst und Cloud-STT nur bei konfiguriertem `stt.cloud`, sonst lokale STT. **Servervorgabe** folgt `stt.provider`. Bei Cloud-STT werden abgeschlossene Blöcke an Sprechpausen bzw. bei Erreichen der konfigurierten Blocklänge transkribiert. `stt.fallback_to_local` steuert den Rückfall auf lokale STT bei Cloud-Fehlern. Der separate Texttest verwendet weiterhin direkt den gewählten Übersetzungsdienst.
- Unter **Einstellungen → Glossar** stehen alle 66 Bibelbücher des evangelischen Kanons zur Auswahl. **Erweitert: Standardglossar (YAML)** erlaubt Änderungen für den aktuellen Tab bis zum Neuladen. Das schreibt keine Datei auf dem Server. Neue Korrekturregeln werden nur in `glossary.yaml` serverseitig freigegeben (`korrekturen: {Fehlschreibung: Glossarbegriff}`); pro Satz ist höchstens eine Einzelwortkorrektur mit maximal einem geänderten Buchstaben erlaubt.
- Der lokale Guardrail prüft im Hintergrund bei niedriger Konfidenz bzw. Log-Wahrscheinlichkeit, auffälligen Wortwiederholungen, einem bekannten Glossar-Tippfehler oder jedem N-ten Satz (`agent` in `config.yaml`). Eine begrenzte Warteschlange verwirft Prüfanfragen bei Überlast statt den Livepfad anzuhalten. Originaltext, Übersetzung und TTS bleiben erhalten; die korrigierte Lesefassung steht separat im Prüfhinweis. `tuning: suggest` meldet nur Vorschläge; `auto` erlaubt zusätzlich Stille-Schritte bis 50 ms bzw. Gain-Schritte bis 0,05 innerhalb der Min-/Max-Grenzen und mit Satz-Cooldown. Änderungen gelten nur für folgende Aufnahmeblöcke derselben Sitzung. Prüfgrund, Akteur und Alt-/Neuwert erscheinen in der Oberfläche und im Serverlog.
- Die Leiste zeigt Aufnahmebeginn → Textausgabe sowie getrennt Aufnahmebeginn → Wiedergabestart. Der Durchschnitt zählt jede ausgegebene Sprachfassung bzw. jeden gestarteten TTS-Chunk. Bei Browser-Aufnahme/-Ausgabe wird auf der Browser-Uhr gemessen. Bei Server-Ausgabe zählt der Start am Audio-Backend, nicht der physikalische Lautsprecher; bei gemischten Browser-/Server-Pfaden sind WebSocket-Wege nur näherungsweise erfasst. Ohne Wortzeiten teilen die Sätze eines Cloud-STT-Blocks dessen Aufnahmezeitpunkt.
- Die Kostentabelle summiert bekannte Beträge ab **Start**, je API/Modell für STT, MT-RU, MT-EN, TTS und Agent. Der Agent läuft lokal und hat keine API-Kosten. Unbekannte Beträge werden gezählt, aber nicht als 0 verrechnet. STT/TTS verwenden konfigurierte Dauerpreise, OpenRouter nutzt API- oder Tariftabellenwerte. EUR ist eine Schätzung mit `usd_to_eur` aus `config.yaml`, kein Live-Wechselkurs.

## Live-Predigtübersetzung mit OpenRouter

1. `OPENROUTER_API_KEY` auf dem Server exportieren und die App neu starten. Der Schlüssel wird nicht im Browser eingegeben.
2. In [`config.yaml`](config.yaml) unter `translation.models.ru` und `translation.models.en` die gewünschten OpenRouter-Modellnamen eintragen. In der Weboberfläche **OpenRouter (Predigt)** auswählen.
3. Jeder abgeschlossene Satz wird parallel ins Russische und Englische übersetzt. Beide Texte erscheinen im Protokoll; vorgelesen wird nur die gewählte Zielsprache. Der Texttest übersetzt nur in die gewählte Sprache und ohne Gesprächskontext.

OpenRouter erhält kein Audio. Je Anfrage werden der aktuelle Text, bis zu `max_context_sentences` abgeschlossene deutsch-zielsprachige Satzpaare (Standard: 3; `0` schaltet den Verlauf ab) und passende Einträge aus [`translation_glossary.yaml`](translation_glossary.yaml) gesendet. Das Glossar gibt die gewünschte Übersetzung deutscher Stichwörter für `ru` und `en` vor; Schreibvarianten bei Bedarf separat eintragen. `translation.glossary_path: null` deaktiviert das Übersetzungsglossar. Fehlgeschlagene Übersetzungen und nicht zuverlässig paarbare Sätze gelangen nicht in den Verlauf.

Für jede Zielsprache sendet der Live-WebSocket ein `telemetry`-Event mit `stage: mt` und derselben `chunk_id`. Es enthält Modell, `prompt_tokens`, `completion_tokens`, `cost_usd_mt` und `mt_latency_ms` für die jeweilige Anfrage. Maßgeblich ist OpenRouters `usage.cost` in USD. Fehlt der Betrag, kann `translation.prices_usd_per_million_tokens` pro Modell je einen Tarif für `prompt` und `completion` hinterlegen. `mt_cost_source` unterscheidet `api`, `price_table` und `unavailable`. Bei `unavailable` ist der Betrag unbekannt, auch wenn das numerische Kostenfeld `0` enthält; unbekannte Beträge werden nicht aufsummiert.

## Einstellungen für Predigten

- **Entwicklungs-PC:** Mit `small` beginnen. **Mac Studio M1:** `large-v3-turbo` mit einer typischen Aufnahme testen und Erkennungsqualität und Verzögerung mit `small` vergleichen. Die Modelle laufen auch auf dem Mac über die CPU (kein Metal); sie werden bei der ersten Nutzung heruntergeladen, wenn sie noch nicht im Cache sind.
- Unter **Einstellungen → Glossar** kannst du seltene Eigennamen eintragen oder das gerade verwendete Bibelbuch hinzufügen. Diese Begriffe werden zuerst berücksichtigt; vom Standardglossar gehen nur so viele weitere ganze Begriffe in den Whisper-Prompt, wie ins Limit passen. Es sind Erkennungshilfen, keine Vorlage: Erkannte Verse werden nicht automatisch durch den Text einer bestimmten Bibelausgabe ersetzt.
- Für Russisch zunächst **DeepL** testen. Mit dem Texttest lässt sich die Übersetzung unabhängig von der Spracherkennung vergleichen.

## Modulare Audio-Pipeline

`AudioPipeline` in [`pipeline.py`](pipeline.py) verarbeitet PCM16-Segmente. Eine Instanz pro Sitzung erhält `TTSProvider` und `TelemetryBus`; STT und Übersetzung sind austauschbar. Ohne explizite Provider verwendet die Pipeline die STT-Konfiguration und OpenRouter aus [`config.yaml`](config.yaml). Sie übersetzt finale STT-Texte parallel in alle konfigurierten Zielsprachen und veröffentlicht je Sprache ein `ChunkEvent` mit gemeinsamer `chunk_id`. `PipelineResult.event` und das optionale TTS-Audio gehören zur gewählten Sprache, `additional_events` enthält die übrigen. STT und gegebenenfalls Agent und TTS werden nur im primären Event abgerechnet. `process_segment(segment)` übernimmt `chunk_id`, `t_capture_ms` und den WAV-Pfad aus der Aufnahme unverändert und gibt die Audio-Referenz abschließend frei. Der WebSocket verwendet eine eigene Streaming-Orchestrierung mit denselben Provider-Schnittstellen; dort laufen auch Untertitel, Audioausgabe und Guardrail.

### TTS-Provider und Ausgabequeues

[`tts_providers.py`](tts_providers.py) implementiert `TTSProvider.synthesize(...)` mit zwei Modi:

- `stable_voice` ist der Default. `tts.voices.ru` und `tts.voices.en` wählen unabhängig voneinander eine feste Piper-/Silero-Stimme. Modelle werden wiederverwendet und die Inferenz je Stimme serialisiert; Original-Audio oder wechselnde Referenzen beeinflussen die Stimme nicht.
- `reference_prosody` ist für einen separat injizierten Voice-Cloning-/Prosodie-Provider vorgesehen. Er wird nur aufgerufen, wenn `tts.reference_prosody_enabled: true` gesetzt ist und der Original-Chunk einen `audio_ref_path` besitzt. Ohne injizierten Provider oder Pfad schlägt nur TTS fehl; die Übersetzung bleibt verfügbar.

```yaml
tts:
  mode: stable_voice
  reference_prosody_enabled: false
  voices:
    ru: piper:ru_RU-irina-medium
    en: piper:en_US-lessac-medium
  cost_usd_per_second: '0'
```

`build_tts_provider(pipeline_config.tts, reference_provider=mein_provider)` bindet den experimentellen Provider über dasselbe Interface an. `cost_usd_per_second` ist für kostenpflichtige lokale Endpunkte vorgesehen und standardmäßig null; ein Referenz-Provider kann seinen Betrag direkt im `TTSResult` liefern. Erfolgreiche Synthese setzt `t_tts_done_ms` und `cost_usd_tts` im `ChunkEvent`; der Live-WebSocket sendet dieselben Felder als `telemetry` mit `stage: tts`. Fehler erscheinen in `tts_error`.

[`tts_output.py`](tts_output.py) serialisiert Synthese und Audioübergabe getrennt für RU und EN. Server- und Browserwiedergabe besitzen ebenfalls getrennte RU-/EN-Queues und verhindern Überlagerungen. Die WebSocket-Verarbeitung wartet nicht auf diese Jobs: Weder ein langsamer noch ein fehlgeschlagener TTS-Job blockiert nachfolgende Transkripte oder Übersetzungen. Auch der Texttest liefert bei einem TTS-Fehler weiterhin die Übersetzung mit `tts_error` statt eines HTTP-500-Fehlers.

### STT für die modulare Pipeline konfigurieren

- `stt.provider: local` (Standard) nutzt `faster-whisper` mit Deutsch, CPU und INT8 – auch auf Apple Silicon, ohne MLX/Metal. `stt.local.model` wählt das Modell; beim ersten Aufruf kann ein Modelldownload nötig sein. Für einen Mac M1 mit 32 GB mit `small` beginnen und `large-v3-turbo` mit einer typischen Predigt vergleichen.
- Für Cloud-STT `stt.provider: cloud` wählen und den Block `stt.cloud` in `config.yaml` aktivieren. `base_url` enthält den API-Präfix (z. B. `https://api.openai.com/v1`); der Anbieter muss multipart `POST /audio/transcriptions` unterstützen. Verwendet werden ein Mono-WAV und das konfigurierte Modell. Für Endpunkte ohne `verbose_json` auf `response_format: json` wechseln. Einen eventuell nötigen Schlüssel über `api_key_env` (Standard `STT_API_KEY`, siehe [`.env.example`](.env.example)) bereitstellen; `null` erlaubt Endpunkte ohne Authentifizierung. Kein automatischer Wechsel auf einen anderen Cloud-Dienst. **Cloud-STT überträgt Audio und die Glossar-Hinweise**; für externe Endpunkte HTTPS verwenden.
- `timeout_s` begrenzt jeden Cloud-Versuch. `retries` erlaubt weitere Versuche bei Timeout, Verbindungsfehlern, HTTP 408, 429 und 5xx. Bleibt der Cloud-Aufruf erfolglos, wird der Fehler geloggt und mit `fallback_to_local: true` dasselbe Segment lokal verarbeitet. Das nächste Segment versucht wieder den konfigurierten Cloud-Dienst.
- [`glossary.yaml`](glossary.yaml) listet `bibelbuecher`, `eigennamen` und `gemeindebegriffe`. Die Begriffe dienen als `prompt` in der Cloud bzw. als Hotwords lokal. `glossary_path` kann relativ zur Konfigurationsdatei angegeben werden; `null` schaltet das Glossar ab.

[`ChunkEvent`](chunk_events.py) enthält pro abgeschlossenem STT-Segment `source_text_final`, `latency_ms` (`t_stt_done_ms - t_capture_ms`, inklusive eventueller Retries/Fallback) und `cost_usd_stt`. `confidence` und `avg_logprob` bleiben leer, wenn der Provider keine verwertbaren Werte liefert. Liegen nur segmentweise Log-Wahrscheinlichkeiten vor, wird deren arithmetisches Mittel ausgegeben. Die STT-Kostenschätzung basiert auf der Audiodauer und `cost_usd_per_second` des erfolgreichen Providers. Fehlversuche können vom Anbieter trotzdem berechnet werden und sind in der Schätzung nicht enthalten.

`end_to_end_latency_ms` endet separat mit fertigem TTS-Audio, nicht der Wiedergabe; ohne TTS endet sie mit der Übersetzung und ohne Übersetzung bleibt sie leer. Die Sitzungssumme und ihre Aufschlüsselung nach Stufe und Modell beziehen sich auf abgeschlossene Verarbeitungen. USD-Beträge werden als `Decimal` berechnet und in JSON als Strings ausgegeben.

### Audio-Capture ausprobieren (WAV oder Mikrofon)

```bash
python capture_test.py --wav beispiel.wav --ring-size 10 --inspect
python capture_test.py --list-devices
python capture_test.py --mic --vad-silence-ms 900 --mic-gain 1.5
```

Der Mikrofontest endet mit **Strg+C**. Optional wählen `--device ID` und `--channel N` den Eingang (Standardkanal `1`, `0` mischt alle Kanäle). Das Skript nutzt Silero VAD aus `faster-whisper` lokal, ohne separaten Modelldownload. Es übersetzt nichts, sondern zeigt pro Segment ID, Aufnahmezeit, Dauer und WAV-Pfad.

| Parameter in `config.yaml` | CLI-Option | Standard und Wirkung |
|---|---|---|
| `vad_silence_ms` | `--vad-silence-ms` | `700`: Pause bis zum Schnitt; für Predigten mit 400–1200 ms beginnen. |
| `mic_gain` | `--mic-gain` | `1.0`: Digitaler Pegelfaktor vor VAD und Speicherung. |
| `min_segment_ms` | `--min-segment-ms` | `300`: Kürzere Abschnitte ohne Vor- und Nachlauf verwerfen. |
| `max_segment_ms` | `--max-segment-ms` | `12000`: Obergrenze inkl. Vor-/Nachlauf, auch ohne Sprechpause. |

Zur Laufzeit: `AudioCaptureSession.configure(...)` oder beim CLI `config.yaml` bzw. `--config DATEI` ändern und `kill -HUP <PID>` senden (PID steht in der Startausgabe). CLI-Optionen haben Vorrang. Stille und Gain gelten ab dem nächsten VAD-Fenster (32 ms), Längengrenzen ab dem nächsten Segment.

WAV-Segmente (16 kHz, mono, PCM16) liegen in einem privaten temporären Sitzungsordner. Der Ringpuffer verdrängt beim Überlauf das älteste Ereignis (Standard: 50). Eine noch von TTS referenzierte Datei wird dabei nicht gelöscht: `CapturedSegment.release()` gibt sie frei und eine bereits verdrängte Datei wird erst dann entfernt. `AudioPipeline.process_segment()` übernimmt diese Freigabe automatisch; andere Aufrufer müssen nicht verarbeitete Segmente selbst freigeben. Am Sitzungsende werden alle Dateien gelöscht. Mit `--inspect` bleiben sie bis zur Enter-Taste verfügbar. Ein harter Prozessabbruch (z. B. `SIGKILL`) kann den temporären Ordner zurücklassen.

`t_capture_ms` ist die Zeit des ersten gespeicherten Samples inklusive Vorlauf, in ganzen Millisekunden. Beim Mikrofon nutzt PortAudio die ADC-Zeit in der monotonen Server-Zeitbasis; bei PulseAudio/ALSA ohne ADC-Zeit wird der Blockbeginn aus Empfangszeit und Blockdauer geschätzt. Bei einer WAV-Datei gibt das CLI die genaue Position relativ zum Dateibeginn aus, keine Live-Latenz.

## Tests

```bash
python -m unittest discover -s testing
```

Die Tests enthalten eine beschleunigte 30-Sekunden-Mock-Predigt inklusive WebSocket, langsamer Guardrail-Prüfung, TTS und Kostenledger. Mit vorhandenem Firefox und geckodriver prüft dieses Kommando zusätzlich das Einstellungsfenster, das Glossar und die Wiedergabe im Sekundentakt (ohne Mikrofon oder echte API-Schlüssel; ohne `--realtime` beschleunigt):

```bash
python -m testing.browser_sermon --realtime
```

Die Cloud-STT-Tests verwenden gemockte HTTP-Antworten. Den kurzen deutschen [Real-Audio-Test](testing/fixtures/README.md) mit lokalem `faster-whisper` separat aktivieren:

```bash
RUN_STT_AUDIO_TEST=1 python -m unittest testing.test_stt_providers.RealAudioSTTTests -v
```

Ist `small` bereits im Hugging-Face-Cache, lässt sich der Test mit `HF_HUB_OFFLINE=1` ohne Netzwerk ausführen.
