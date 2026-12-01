
import pyttsx3
import tempfile
import os

def text_to_speech(text):

    engine = pyttsx3.init()

    engine.setProperty("rate", 160)
    engine.setProperty("volume", 1.0)

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as audio_file:
        audio_path = audio_file.name

    try:
        engine.save_to_file(text, audio_path)
        engine.runAndWait()
        engine.stop()

        with open(audio_path, "rb") as file:
            audio_bytes = file.read()

        return audio_bytes

    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)
