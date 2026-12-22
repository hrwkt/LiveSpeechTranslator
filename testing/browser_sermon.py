"""Optionaler Firefox-E2E-Test: .venv/bin/python -m testing.browser_sermon.

Benötigt Firefox, geckodriver und die vorhandenen Projektabhängigkeiten.
Kein Mikrofon, keine Modelle und keine Provider-Zugänge nötig. Die 30 Sekunden
PCM werden beschleunigt übertragen (Alternative: --realtime). Die Latenz im
beschleunigten Modus entspricht nicht der Latenz einer echten Aufnahme.
"""

import argparse
from contextlib import contextmanager
from decimal import Decimal
from http.client import HTTPConnection
import io
import json
import logging
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from unittest.mock import patch
import wave


# Je 10 Sekunden PCM für zwei Live-Prüfungen und den abschließenden Flush.
SERMON = (
    ("Wir lesen heute aus Johanes.", "Сегодня мы читаем Евангелие от Иоанна.",
     "Today we read from the Gospel of John."),
    ("Das Licht scheint in der Dunkelheit.", "Свет сияет во тьме.",
     "The light shines in the darkness."),
    ("Geht in Frieden.", "Идите с миром.", "Go in peace."),
)
SECONDS_PER_CHUNK = 10
SAMPLE_RATE = 16_000


def wait_for(check, description, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.05)
    raise AssertionError(f"Zeitüberschreitung: {description}")


def request(port, method, path, data=None, *, timeout=10):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = json.dumps(data).encode() if data is not None else None
        connection.request(method, path, body=payload, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        body = response.read()
        if response.status >= 400:
            raise RuntimeError(f"{method} {path}: HTTP {response.status}: {body.decode(errors='replace')}")
        return json.loads(body) if body else None
    finally:
        connection.close()


def loopback_socket():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    return listener


@contextmanager
def firefox(driver):
    with loopback_socket() as listener:
        port = listener.getsockname()[1]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([driver, "--host", "127.0.0.1", "--port", str(port)],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            def ready():
                if process.poll() is not None:
                    raise RuntimeError(f"geckodriver wurde beendet (Code {process.returncode}).")
                try:
                    return request(port, "GET", "/status", timeout=1)["value"]["ready"]
                except OSError:
                    return False

            wait_for(ready, "geckodriver wird bereit")
            session = request(port, "POST", "/session", {"capabilities": {"alwaysMatch": {
                "browserName": "firefox", "moz:firefoxOptions": {
                    "args": ["-headless"],
                    "prefs": {"media.autoplay.default": 0, "media.volume_scale": "0.0"},
                },
                "timeouts": {"pageLoad": 10_000, "script": 5_000},
            }}}, timeout=30)["value"]
            prefix = f"/session/{session['sessionId']}"

            def webdriver(command, data):
                return request(port, "POST", prefix + command, data)["value"]

            try:
                yield webdriver, session["capabilities"]["browserVersion"]
            finally:
                request(port, "DELETE", prefix)
        except Exception:
            log.seek(max(0, log.seek(0, io.SEEK_END) - 6000))
            if output := log.read().decode(errors="replace").strip():
                logging.error("geckodriver-/Firefox-Log:\n%s", output)
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@contextmanager
def app_server(directory):
    import uvicorn

    import main
    from pipeline import TranslationResult
    from pipeline_config import LocalSTTConfig, PipelineConfig, STTConfig, TTSConfig
    from settings import SettingsStore

    class MockMT:
        async def translate(self, text, *, source_lang, target_lang, context):
            assert source_lang == "de"
            column, cost = {"ru": (1, "0.002"), "en": (2, "0.003")}[target_lang]
            translation = next(row[column] for row in SERMON if row[0] == text)
            return TranslationResult(translated_text=translation, model_name=f"mock-{target_lang}",
                                     cost_usd=cost)

    chunks = []

    def transcribe(pcm, source_lang, *_args, **_kwargs):
        assert source_lang == "de"
        index = len(chunks)
        assert len(pcm) == SECONDS_PER_CHUNK * SAMPLE_RATE * 2, f"Unerwartete PCM-Größe: {len(pcm)}"
        assert struct.unpack_from("<h", pcm)[0] == 1000 * (index + 1), "PCM-Reihenfolge/Format falsch"
        chunks.append(len(pcm))
        return [(SERMON[index][0], float(SECONDS_PER_CHUNK))], "de"

    # Ein Viertelsekündchen leiser Ton, mit Header und Dauer für die echte TTS-Abrechnung.
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        period = struct.pack("<40h", *([200] * 20 + [-200] * 20))
        wav.writeframes(period * 100)
    wav_bytes = wav_buffer.getvalue()

    def synthesize(text, voice_id):
        assert text in {row[1] for row in SERMON} and "ru" in voice_id, (text, voice_id)
        return wav_bytes, SAMPLE_RATE, "mock-wav"

    config = PipelineConfig(source_lang="de", target_languages=("ru", "en"), usd_to_eur=Decimal("0.92"),
                            stt=STTConfig(local=LocalSTTConfig(cost_usd_per_second="0.001")),
                            tts=TTSConfig(cost_usd_per_second="0.004"))
    glossary = "bibelbuecher: [Johannes]\nkorrekturen: {Johanes: Johannes}\n"
    store = SettingsStore(directory / "settings.json")
    server_log = io.StringIO()
    handler = logging.StreamHandler(server_log)
    previous_level = main.logger.level
    main.logger.addHandler(handler)
    main.logger.setLevel(logging.INFO)
    try:
        with patch.multiple(main, settings_store=store, pipeline_config=config, glossary_source=lambda: glossary,
                            transcribe_pcm16=transcribe, openrouter_provider=MockMT, synthesize_wav=synthesize), \
             patch.object(main, "translate_text", side_effect=AssertionError("Unerwarteter MT-Provider")):
            with loopback_socket() as listener:
                port = listener.getsockname()[1]
                # uvicorns Standard-Logging würde Logger-Handler zurücksetzen.
                server = uvicorn.Server(uvicorn.Config(main.app, log_config=None, timeout_graceful_shutdown=3))
                worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
                worker.start()
                try:
                    wait_for(lambda: server.started, "FastAPI/uvicorn wird bereit")
                    yield port, chunks, server_log
                finally:
                    server.should_exit = True
                    worker.join(timeout=6)
                    if worker.is_alive():
                        raise RuntimeError("uvicorn konnte nicht beendet werden.")
    finally:
        main.logger.removeHandler(handler)
        main.logger.setLevel(previous_level)


def check_browser(webdriver, port, *, realtime):
    def js(script, *args):
        return webdriver("/execute/sync", {"script": script, "args": args})

    def page_js(source, *args):
        # WebDriver-JS läuft in Firefox in einer Sandbox. Ein kurzlebiges
        # Script-Element greift im Seitenscope auf die echten UI-Helfer und `ws` zu.
        result = js("""
            const [source, ...args] = arguments;
            const script = document.createElement("script");
            script.textContent = `try {
                (${source})(...${JSON.stringify(args)});
                document.currentScript.dataset.result = "ok";
            } catch (error) {
                document.currentScript.dataset.result = String(error);
            }`;
            document.head.append(script);
            const result = script.dataset.result;
            script.remove();
            return result;
        """, source, *args)
        assert result == "ok", f"Fehler beim Einspeisen im Seitenscope: {result}"

    webdriver("/url", {"url": f"http://127.0.0.1:{port}/"})
    wait_for(lambda: js('return document.getElementById("wsBadge")?.classList.contains("ok");'),
             "UI-WebSocket verbindet sich")
    wait_for(lambda: js('return !document.getElementById("bibleBook").disabled;'), "Bibelbücher werden geladen")
    webdriver("/window/rect", {"width": 460, "height": 660})
    page_js("""() => {
        const click = id => document.getElementById(id).click();
        const assert = (condition, message) => { if (!condition) throw new Error(message); };
        assert(!els.settingsDialog.open, "Einstellungen sind anfangs geschlossen");
        els.openSettingsBtn.focus();
        click("openSettingsBtn");
        assert(els.settingsDialog.matches(":modal") && document.activeElement.id === "audioTab", "Modaler Dialog mit Fokus");
        const dialogBody = els.settingsDialog.querySelector(".settings-body");
        assert(dialogBody.scrollWidth <= dialogBody.clientWidth, "Audio-Einstellungen passen auch bei schmalem Fenster");
        document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight" }));
        assert(document.activeElement.id === "processingTab", "Reiter per Pfeiltaste erreichbar");
        els.translationProvider.value = "deepl";
        els.translationProvider.dispatchEvent(new Event("change"));
        click("goToAccessBtn");
        assert(!els.keySettings.hidden && els.providerKey.type === "password", "Passwortfeld für DeepL");
        assert(els.accessProvider.textContent.includes("DeepL"), "Gewählter Dienst in Zugangsdaten sichtbar");
        els.providerKey.value = "browser-test-key";
        click("saveKeyBtn");
        assert(!els.providerKey.value && els.keyStatus.textContent.includes("übernommen"), "Schlüssel vorübergehend übernommen");
        click("clearKeyBtn");
        assert(els.keyStatus.textContent.includes("Kein Browser-Schlüssel"), "Schlüssel entfernt");
        click("glossaryTab");
        els.bibleBook.value = "Johannes";
        els.bibleBook.dispatchEvent(new Event("change"));
        assert(els.sttContext.value.startsWith("Johannes, "), "Bibelbuch als vorrangiger Hinweis eingefügt");
        els.settingsDialog.querySelector(".advanced-glossary summary").click();
        els.applyGlossaryBtn.click();
    }""")
    wait_for(lambda: js('return document.getElementById("glossaryStatus").textContent.includes("übernommen");'),
             "Geöffneter YAML-Editor übernimmt das Glossar")
    js('document.querySelector(".settings-footer button").click();')
    assert js('return !document.getElementById("settingsDialog").open && document.activeElement.id === "openSettingsBtn";'), \
        "Fertig schließt das Einstellungsfenster und gibt den Fokus zurück"
    js('document.getElementById("openSettingsBtn").click();')
    webdriver("/actions", {"actions": [{"type": "key", "id": "keyboard", "actions": [
        {"type": "keyDown", "value": "\ue00c"}, {"type": "keyUp", "value": "\ue00c"},
    ]}]})
    assert js('return !document.getElementById("settingsDialog").open;'), "Escape schließt den Dialog"
    webdriver("/window/rect", {"width": 1200, "height": 800})
    page_js("""() => {
        els.liveBackend.value = "configured";
        els.translationProvider.value = "openrouter";
        els.targetLang.value = "ru";
        els.liveRu.checked = els.liveEn.checked = true;
        els.ttsEnabled.checked = true;
        els.outputMode.value = "browser";
        sendConfig();
        const summary = document.getElementById("costSummary");
        if (!summary.parentElement.open) summary.click();
        const badge = document.getElementById("audioLatency");
        badge.dataset.e2eMeasurements = "0";
        // Nur numerische DOM-Aktualisierungen zählen, nicht den Sitzungsreset.
        new MutationObserver(records => {
            for (const record of records) {
                for (const node of record.addedNodes) {
                    if (/^Audio: aktuell [0-9]+ ms/.test(node.textContent)) {
                        badge.dataset.e2eMeasurements = Number(badge.dataset.e2eMeasurements) + 1;
                    }
                }
            }
        }).observe(badge, {childList: true});
        sendAudioEvent("audio_start");
    }""")
    interval = 1 if realtime else SECONDS_PER_CHUNK
    duration = len(SERMON) * SECONDS_PER_CHUNK
    started = time.monotonic()
    for end in range(interval, duration + 1, interval):
        if realtime:
            time.sleep(max(0, started + end - time.monotonic()))
        event = "audio_end" if end == duration else "audio_check" if end % SECONDS_PER_CHUNK == 0 else None
        page_js("""(chunk, samples, ageMs, event) => {
            if (ws?.readyState !== WebSocket.OPEN) throw new Error("UI-WebSocket nicht offen");
            const pcm = new Int16Array(samples);
            for (let i = 0; i < pcm.length; i++) {
                pcm[i] = (i % 80 < 40 ? 1 : -1) * 1000 * (chunk + 1);
            }
            // sendPcmChunks schickt audio_clock und danach den binären PCM-Frame.
            sendPcmChunks([{pcm, captureMs: Math.max(0, performance.now() - ageMs)}]);
            if (event) sendAudioEvent(event, true);
        }""", (end - 1) // SECONDS_PER_CHUNK, interval * SAMPLE_RATE, 1000 if realtime else 200, event)

    def read_dom():
        nonlocal dom
        dom = js("""
            const el = (id) => document.getElementById(id);
            return {
                rows: Array.from(el("translationLog").querySelectorAll(".log-row"), row => ({
                    de: row.querySelector(".entry > div")?.innerText,
                    sourceMeta: row.querySelector(".entry-meta")?.innerText,
                    languages: Object.fromEntries(Array.from(row.querySelectorAll(".translation-line"), line =>
                        [line.lang, line.firstElementChild.innerText])),
                    hint: row.querySelector("details.review")?.innerText,
                    replay: row.querySelector(".audio-slot button")?.innerText,
                })),
                cost: el("costSummary").innerText,
                costRows: Array.from(el("costRows").rows, row => Array.from(row.cells, cell => cell.innerText)),
                session: el("sessionInfo").innerText,
                latency: el("textLatency").innerText,
                audioLatency: el("audioLatency").innerText,
                audioMeasurements: Number(el("audioLatency").dataset.e2eMeasurements),
                alert: el("alertBox").innerText,
            };
        """)
        if dom["alert"]:
            raise AssertionError(f"UI-Fehler: {dom['alert']}")
        return (len(dom["rows"]) >= len(SERMON)
                and all({"ru", "en"} <= row["languages"].keys() for row in dom["rows"])
                and "0,048 USD" in dom["cost"]
                and any(row[0] == "Prüfassistent" for row in dom["costRows"])
                and any(row.get("hint") for row in dom["rows"])
                and dom["audioMeasurements"] >= len(SERMON))

    dom = None
    try:
        wait_for(read_dom, "Predigttexte, Prüfhinweis und Sitzungskosten erscheinen")
    except AssertionError as exc:
        raise AssertionError(f"{exc}\nLetzter DOM-Stand: {dom}") from exc
    assert len(dom["rows"]) == len(SERMON), dom
    for row, (de, ru, en) in zip(reversed(dom["rows"]), SERMON):
        assert row["de"] == de and "Erkannt: DE" in row["sourceMeta"], row
        assert row["languages"] == {"ru": ru, "en": en}, row
        assert re.fullmatch(r"▶ Russisch(?: \([^)]*\))? erneut abspielen", row.get("replay", "")), row
    hint = dom["rows"][-1]["hint"]
    assert all(text in hint for text in ("Korrekturhinweis", "Johanes", "Johannes", "Glossar-Tippfehler")), hint
    assert dom["cost"] == "Sitzungskosten: 0,048 USD / 0,04416 EUR", dom["cost"]
    costs = {stage: (model, usd) for stage, model, usd, _eur, _unknown in dom["costRows"]}
    stt_model, stt_price = costs.get("STT", ("", ""))
    assert stt_model.startswith("faster-whisper/") and stt_price == "0,03 USD", costs
    assert costs.get("Übersetzung RU") == ("OpenRouter/mock-ru", "0,006 USD"), costs
    assert costs.get("Übersetzung EN") == ("OpenRouter/mock-en", "0,009 USD"), costs
    assert costs.get("Prüfassistent") == ("guardrail/rules-v1", "0,00 USD"), costs
    assert costs.get("TTS") == ("mock-wav", "0,003 USD"), costs
    assert re.fullmatch(r"Text: aktuell \d+ ms · Ø \d+ ms", dom["latency"]), dom["latency"]
    assert dom["audioMeasurements"] == len(SERMON), dom
    assert re.fullmatch(r"Audio: aktuell \d+ ms · Ø \d+ ms", dom["audioLatency"]), dom["audioLatency"]
    return dom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realtime", action="store_true", help="30 PCM-Frames im Sekundentakt senden")
    options = parser.parse_args()
    driver = shutil.which("geckodriver")
    if not driver:
        print("Übersprungen: geckodriver ist nicht im PATH.")
        return
    temp_root = Path("/tmp/opencode")
    with tempfile.TemporaryDirectory(prefix="browser-sermon-", dir=temp_root if temp_root.is_dir() else None) as tmp:
        with app_server(Path(tmp)) as (port, chunks, server_log), firefox(driver) as (webdriver, version):
            dom = check_browser(webdriver, port, realtime=options.realtime)
            assert sum(chunks) == 30 * SAMPLE_RATE * 2, chunks
            reviews = [json.loads(line.removeprefix("Guardrail "))
                       for line in server_log.getvalue().splitlines() if line.startswith("Guardrail ")]
            assert len(reviews) == 1, reviews
            review = reviews[0]
            assert review["session_id"] in dom["session"], (review, dom["session"])
            assert any((change["action"], change["old"], change["new"]) == ("annotation", "Johanes", "Johannes")
                       for change in review["changes"]), review
    mode = "Echtzeit" if options.realtime else "beschleunigt"
    print(f"Firefox {version}: 30 s PCM ({mode}), DE/RU/EN, Guardrail und Mock-TTS geprüft.")
    print(f"{dom['cost']} · {dom['latency']} · {dom['audioLatency']}")


if __name__ == "__main__":
    main()
