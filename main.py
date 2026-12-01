
import os
from dotenv import load_dotenv

from agents import (
    Agent,
    Runner,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    set_tracing_disabled
)

# Load environment variables
load_dotenv()

# Disable OpenAI tracing for third-party API
set_tracing_disabled(True)

# Groq API client
client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=os.getenv("GROQ_BASE_URL")
)

# Connect AI model
model = OpenAIChatCompletionsModel(
    model=os.getenv("GROQ_MODEL"),
    openai_client=client
)

# Create AI Agent
agent = Agent(
    name="Smart Assistant",
    instructions="""
    You are a helpful AI assistant.
    Answer questions clearly and accurately.
    You can communicate in English and Roman Urdu.
    Explain technical topics in beginner-friendly language.
    """,
    model=model
)S

# Run the agent
def main():
    print("================================")
    print("   SMART AI AGENT STARTED")
    print("================================")

    while True:
        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Agent: Goodbye!")
            breakS

        result = Runner.run_sync(agent, user_input)

        print("\nAgent:", result.final_output)


if __name__ == "__main__":
    main()
