import time
from queue import Queue
from TTS.api import TTS

def tts_loop(translated_queue: Queue, audio_queue: Queue, language: str, model_map: dict, stop_event=None):
    if language not in model_map:
        raise ValueError(f"Unsupported language '{language}'")

    tts = TTS(model_map[language])
    print(f"[TTS] Started with language {language}")

    while not stop_event.is_set():
        try:
            text = translated_queue.get(block=True)
            if not text:
                translated_queue.task_done()
                continue

            wav = tts.tts(text)


            # In Audio-Queue legen (numpy + sample rate)
            audio_queue.put((wav, tts.synthesizer.output_sample_rate))
            translated_queue.task_done()
        except Exception as e:
            print(f"[TTS Error] {e}")
