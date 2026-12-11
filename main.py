import threading
from queue import Queue

from stt import stt_loop
from translate import translation_loop
from tts import tts_loop
from audio_output import audio_output_loop

# =====================
# Configuration

LANGUAGE = "en"  # "de", "en"

MODEL_MAP = {
        "de": "tts_models/de/thorsten/tacotron2-DDC",
        "en": "tts_models/en/ljspeech/tacotron2-DDC",
    }
#    tts_models/rus/fairseq/vits

# =====================
# Queues
# =====================
queue_stt_text = Queue()
queue_translated_text = Queue()
queue_audio_output = Queue()

# Stop Event for threads
stop_event = threading.Event()


# =====================
# Threads
# =====================
thread_stt = threading.Thread(
    target=stt_loop,
    args=(queue_stt_text, stop_event),
    daemon=True
)

thread_translator = threading.Thread(
    target=translation_loop,
    args=(queue_stt_text, queue_translated_text, LANGUAGE, stop_event),
    daemon=True
)

thread_tts = threading.Thread(
    target=tts_loop,
    args=(queue_translated_text, queue_audio_output, LANGUAGE, MODEL_MAP,stop_event),
    daemon=True
)

thread_audio_output = threading.Thread(
    target=audio_output_loop,
    args=(queue_audio_output, stop_event),
    daemon=True
)

# =====================
# Threads
# =====================
def start_threads():
    thread_stt.start()
    thread_translator.start()
    thread_tts.start()
    thread_audio_output.start()
    print("[Main] All threads started.")



# =====================
# Main Loop
# =====================
def main():
    start_threads()
    print("Pipeline running. Press Ctrl+C to stop.")
    try:
        while True:
            threading.Event().wait(1)
    except KeyboardInterrupt:
        print("Stopping all threads...")
        stop_event.set()

        # Dummy push, damit Threads nicht blockieren
        queue_translated_text.put(None)
        queue_audio_output.put((None, None))

        thread_stt.join(timeout=2)
        thread_translator.join(timeout=2)
        thread_tts.join(timeout=2)
        thread_audio_output.join(timeout=2)
        print("All threads stopped")



# =====================
# Entry Point
# =====================
if __name__ == "__main__":
    main()
