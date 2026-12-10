import base64
from groq import Groq
import os
from urllib.parse import quote
from urllib.request import Request, urlopen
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


# ---------------- CONFIGURATION ----------------

load_dotenv()
set_tracing_disabled(True)

st.set_page_config(
    page_title="NEXORA AI",
    page_icon="✨",
    layout="wide"
)


# ---------------- CUSTOM DARK UI ----------------

st.markdown("""
<style>
.stApp {
    background: #17191f;
    color: #eeeeef;
}

[data-testid="stSidebar"] {
    background: #202229;
    border-right: 1px solid #343640;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1000px;
    padding-top: 2rem;
    padding-bottom: 5rem;
}

h1, h2, h3, p, label {
    color: #eeeeef;
}

.nexora-logo {
    font-size: 27px;
    font-weight: 750;
    color: #e58b6d;
    letter-spacing: 1px;
}

.nexora-subtitle {
    color: #a6a8b2;
    font-size: 13px;
}

.welcome-title {
    font-size: 38px;
    font-weight: 650;
    text-align: center;
    color: #f2eee9;
    margin-top: 100px;
}

.welcome-text {
    text-align: center;
    color: #a6a8b2;
    font-size: 16px;
    margin-bottom: 35px;
}

div.stButton > button {
    background: #d97757;
    color: white;
    border: none;
    border-radius: 12px;
    padding: 9px 16px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #e58b6d;
    color: white;
    border: none;
}

[data-testid="stChatMessage"] {
    background: #22252d;
    border: 1px solid #343640;
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 15px;
}

[data-testid="stChatInput"] {
    border-radius: 15px;
}

.stCaption {
    color: #a6a8b2;
}

hr {
    border-color: #343640;
}

</style>
""", unsafe_allow_html=True)


# ---------------- GROQ CONNECTION ----------------

api_key = os.getenv("GROQ_API_KEY")
base_url = os.getenv("GROQ_BASE_URL")
model_name = os.getenv("GROQ_MODEL")

if not api_key or not base_url or not model_name:
    st.error("Groq configuration missing. Please check your .env file.")
    st.stop()
vision_client = Groq(
    api_key=api_key,
    base_url="https://api.groq.com"
)

vision_model = os.getenv("GROQ_VISION_MODEL")
def analyze_image(uploaded_image, question):

    image_bytes = uploaded_image.getvalue()

    if len(image_bytes) > 20 * 1024 * 1024:
        raise ValueError("Image size must be under 20 MB.")

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")

    image_type = uploaded_image.type or "image/jpeg"

    completion = vision_client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": question or "Describe this image in simple language."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image_type};base64,{encoded_image}"
                        }
                    }
                ]
            }
        ],
        max_completion_tokens=500
    )

    return completion.choices[0].message.content

def generate_image(prompt):

    api_key = os.getenv("POLLINATIONS_API_KEY")

    if not api_key:
        raise ValueError("Pollinations API key is missing in .env")

    encoded_prompt = quote(prompt)

    url = f"https://gen.pollinations.ai/image/{encoded_prompt}?model=flux"

    request = Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}"
        }
    )

    with urlopen(request, timeout=180) as response:
        return response.read()


client = AsyncOpenAI(
    api_key=api_key,
    base_url=base_url
)

model = OpenAIChatCompletionsModel(
    model=model_name,
    openai_client=client
)


# ---------------- AI AGENT ----------------

agent = Agent(
    name="NEXORA AI",
    instructions="""
    You are NEXORA AI, a helpful and intelligent AI assistant.
    Communicate in English and Roman Urdu.
    Explain everything in simple language.
    Be friendly, professional and helpful.
    """,
    model=model
)


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown(
        '<div class="nexora-logo">✦ NEXORA AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="nexora-subtitle">Your intelligent AI workspace</div>',
        unsafe_allow_html=True
    )

    st.divider()

    if st.button("＋  New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("### Recent Conversation")

    if st.session_state.messages:
        st.caption(
            st.session_state.messages[0]["content"][:45]
        )
    else:
        st.caption("No conversations yet.")

    st.divider()

    st.markdown("### 🎙️ Voice Assistant")

    audio = st.audio_input("Record your message")

    voice_button = st.button(
        "🎤 Send Voice Message",
        use_container_width=True
    )

    st.divider()

    st.caption("Powered by Groq + OpenAI Agents SDK")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------- MAIN SCREEN ----------------

st.markdown(
    '<div class="nexora-logo">✦ NEXORA AI</div>',
    unsafe_allow_html=True
)

st.caption("Your personal AI assistant")


if not st.session_state.messages:

    st.markdown(
        '<div class="welcome-title">What can I help you with?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="welcome-text">'
        'Ask questions, learn something new, or explore ideas.'
        '</div>',
        unsafe_allow_html=True
    )


# ---------------- DISPLAY CHAT HISTORY ----------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ---------------- IMAGE UPLOAD ----------------

st.divider()

st.markdown("### 🖼️ Image Assistant")

uploaded_image = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg", "webp"]
)

if uploaded_image:
    st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)

image_question = st.text_input(
    "Ask something about this image",
    placeholder="What is in this picture?"
)

analyze_button = st.button("🔍 Analyze Image")
if analyze_button:

    if uploaded_image is None:
        st.warning("Please upload an image first.")

    else:
        with st.spinner("NEXORA is analyzing your image..."):

            try:
                response = analyze_image(
                    uploaded_image,
                    image_question
                )

                st.markdown("### 🤖 NEXORA AI Response")
                st.write(response)

                st.session_state.messages.append({
                    "role": "user",
                    "content": f"Image question: {image_question}"
                })

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:
                st.error(f"Image Analysis Error: {e}")

# ---------------- AI IMAGE GENERATOR ----------------

st.divider()

st.markdown("### 🎨 AI Image Generator")

image_prompt = st.text_area(
    "Describe the image you want to create",
    placeholder="A beautiful futuristic city at sunset..."
)

generate_button = st.button("✨ Generate Image")

if generate_button:

    if not image_prompt.strip():
        st.warning("Please enter an image description.")

    else:
        with st.spinner("NEXORA is creating your image..."):

            try:
                generated_image = generate_image(image_prompt.strip())

                st.image(
                    generated_image,
                    caption="Generated by NEXORA AI",
                    use_container_width=True
                )

                st.download_button(
                    "⬇️ Download Image",
                    data=generated_image,
                    file_name="nexora_generated_image.jpg",
                    mime="image/jpeg"
                )

            except Exception as e:
                st.error(f"Image Generation Error: {e}")

# ---------------- USER INPUT ----------------

text_input = st.chat_input("Message NEXORA AI...")

user_input = None

# Voice input takes priority when its button is clicked
if voice_button:

    if audio is not None:

        try:
            with st.spinner("Converting your voice to text..."):
                user_input = speech_to_text(audio)

        except Exception as e:
            st.error(f"Voice recognition error: {e}")

    else:
        st.warning("Please record your voice first.")

else:
    user_input = text_input


# ---------------- PROCESS MESSAGE ----------------

if user_input and user_input.strip():

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        with st.spinner("NEXORA is thinking..."):

            try:

                result = Runner.run_sync(agent, user_input)

                response = result.final_output

                st.markdown(response)

                # Generate voice response
                try:
                    with st.spinner("Generating voice response..."):

                        audio_bytes = text_to_speech(response)

                    if audio_bytes:
                        st.audio(
                            audio_bytes,
                            format="audio/wav"
                        )

                except Exception as voice_error:
                    st.warning(
                        f"Voice output unavailable: {voice_error}"
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:
                st.error(f"AI Error: {e}")

