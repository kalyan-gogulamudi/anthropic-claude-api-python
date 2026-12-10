import anthropic
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
print("API Key loaded:", api_key[:10] if api_key else "NOT FOUND")

client = anthropic.Anthropic(api_key=api_key)


def add_user_message(messages, text):
    user_message = {"role": "user", "content": text}
    messages.append(user_message)

def add_assistant_message(messages, text):
    assistant_message = {"role": "assistant", "content": text}
    messages.append(assistant_message)

def chat(messages, system=None, temperature=1.0):
    params = {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 1000,
        "messages": messages,
        "temperature": temperature
    }
    if system:
        params["system"] = system

    message = client.messages.create(**params)
    return message.content[0].text


# Low temperature - more predictable
messages = []
add_user_message(messages, "Write a short poem about Python programming.")
answer = chat(messages, temperature=0.0)
print("Low temperature (predictable):", answer)

# High temperature - more creative
messages = []
add_user_message(messages, "Write a short poem about Python programming.")
answer = chat(messages, temperature=1.0)
print("High temperature (creative):", answer)