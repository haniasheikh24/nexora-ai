
import os
import streamlit as st

from dotenv import load_dotenv
from agents import (
    Agent,
    Runner,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    set_tracing_disabled
)

from voice.speech_to_text import speech_to_text
from voice.text_to_speech import text_to_speech

# Load API configuration
load_dotenv()
set_tracing_disabled(True)

# Page configuration
st.set_page_config(
    page_title="Smart AI Assistant",
    page_icon="🤖",
    layout="centered"
)

# Connect Groq API
client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=os.getenv("GROQ_BASE_URL")
)

model = OpenAIChatCompletionsModel(
    model=os.getenv("GROQ_MODEL"),
    openai_client=client
)

# Create AI Agent
agent = Agent(
    name="Smart Assistant",
    instructions="""
    You are a helpful AI assistant.
    Communicate in English and Roman Urdu.
    Explain everything in simple language.
    Be friendly and helpful.
    """,
    model=model
)

# Frontend design
st.title("🤖 Smart AI Assistant")
st.caption("Your personal AI assistant powered by Groq.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
if st.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Voice input
st.subheader("🎙️ Voice Assistant")

audio = st.audio_input("Record your voice")

# Process voice recording
voice_button = st.button("🎤 Send Voice Message")

user_input = st.chat_input("Message your AI assistant...")

if voice_button and audio is not None:
    try:
        with st.spinner("Converting voice to text..."):
            user_input = speech_to_text(audio)

    except Exception as e:
        st.error(f"Voice recognition error: {e}")
        user_input = None

# Process user message
if user_input:

    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                result = Runner.run_sync(agent, user_input)

                response = result.final_output

                st.markdown(response)

                # Generate voice response
                with st.spinner("Generating voice..."):
                    audio_bytes = text_to_speech(response)

                if audio_bytes:
                    st.audio(
                        audio_bytes,
                        format="audio/wav"
                    )

                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )

            except Exception as e:
                st.error(f"Error: {e}")
