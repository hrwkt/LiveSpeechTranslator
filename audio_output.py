import time
import numpy as np
import sounddevice as sd
from queue import Queue, Empty

def audio_output_loop(audio_queue: Queue, stop_event=None):
    """
    Spielt Audio aus der audio_queue über sounddevice ab.
    Audio-Queue enthält (wav numpy array, sample_rate)
    """
    print("[Audio Output] Started with sounddevice")

    while not (stop_event and stop_event.is_set()):
        try:
            # queue.get mit Timeout, damit Stop-Event reagiert
            wav, sample_rate = audio_queue.get(timeout=0.1)

            if wav is None:
                audio_queue.task_done()
                continue
            
            if isinstance(wav, list):
                # Liste von Skalar-Arrays oder Chunks → flach machen
                wav = np.array(wav, dtype=np.float32).flatten()

            print("[TTS]", type(wav), wav.shape, wav.dtype, "max", np.abs(wav).max())

            # Sicherstellen, dass Audio float32 ist (sounddevice erwartet -1..1)
            if wav.dtype != np.float32:
                wav = wav.astype(np.float32)

            # Direkt abspielen
            sd.play(wav, samplerate=sample_rate)
            sd.wait()  # Blockiert bis Audio fertig ist

            audio_queue.task_done()

        except Empty:
            # Kein Audio in Queue → prüfe Stop-Event erneut
            continue
        except Exception as e:
            print(f"[Audio Output Error] {e}")
            time.sleep(0.1)
