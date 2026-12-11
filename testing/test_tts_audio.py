import time
import threading
from queue import Queue
from threading import Event

from tts import tts_loop
from audio_output import audio_output_loop

# -----------------------
# TTS Model Mapping
# -----------------------
# Passe diese Modelle ggf. an deine installierten TTS Modelle an
MODEL_MAP = {
    "en": "tts_models/en/ljspeech/tacotron2-DDC",
    "de": "tts_models/de/thorsten/tacotron2-DDC"
}

LANGUAGE = "en"   # oder "de"


def main():
    translated_queue = Queue()
    audio_queue = Queue()
    stop_event = Event()

    # -----------------------
    # Threads starten
    # -----------------------
    tts_thread = threading.Thread(
        target=tts_loop,
        args=(translated_queue, audio_queue, LANGUAGE, MODEL_MAP, stop_event),
        daemon=True
    )

    audio_thread = threading.Thread(
        target=audio_output_loop,
        args=(audio_queue, stop_event),
        daemon=True
    )

    tts_thread.start()
    audio_thread.start()

    print("Test läuft – Text eingeben (leer = Ende)")

    # -----------------------
    # Testeingaben
    # -----------------------
    try:
        while True:
            text = input("> ")
            if not text.strip():
                break

            translated_queue.put(text)

    except KeyboardInterrupt:
        print("\nAbbruch durch Benutzer")

    # -----------------------
    # Sauber beenden
    # -----------------------
    print("Stoppe Threads...")
    stop_event.set()

    # Dummy push, damit Threads nicht blockieren
    translated_queue.put(None)
    audio_queue.put((None, None))

    tts_thread.join(timeout=2)
    audio_thread.join(timeout=2)

    print("Fertig.")


if __name__ == "__main__":
    main()
