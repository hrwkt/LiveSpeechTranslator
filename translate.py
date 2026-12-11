import time
from deep_translator import GoogleTranslator

# =====================
# TRANSLATION LOOP
# =====================
def translation_loop(stt_queue, translated_queue, language, stop_event=None):
    translator = GoogleTranslator(source="auto", target=language)

    while not stop_event.is_set():
        try:
            text = stt_queue.get(block=True)

            if not text:
                stt_queue.task_done()
                continue

            translated = translator.translate(text)
            translated_queue.put(translated)

            stt_queue.task_done()

        except Exception as e:
            print(f"[Translator Error] {e}")
            time.sleep(0.5)
