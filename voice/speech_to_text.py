
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

def speech_to_text(audio_file):

    transcription = client.audio.transcriptions.create(
        file=(
            audio_file.name,
            audio_file.getvalue(),
            audio_file.type
        ),
        model="whisper-large-v3-turbo",
        response_format="text"
    )

    return transcription
