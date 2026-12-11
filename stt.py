from RealtimeSTT import AudioToTextRecorder
import time

def stt_loop(stt_queue, stop_event=None):
    recorder = AudioToTextRecorder()
    print("Wait until it says 'speak now'")

    def process_text(text):
        if text:
            stt_queue.put(text)

    try:
        while not stop_event.is_set():
            recorder.text(process_text)
            time.sleep(0.1)  # kleine Pause, um CPU nicht voll zu blockieren

    except Exception as e:
        print(f"[STT Error] {e}")
