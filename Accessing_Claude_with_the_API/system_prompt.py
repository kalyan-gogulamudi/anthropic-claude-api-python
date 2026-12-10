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

def chat(messages, system=None):
    params = {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 1000,
        "messages": messages,
    }
    if system:
        params["system"] = system

    message = client.messages.create(**params)
    return message.content[0].text


# Start with an empty message list
messages = []

# Without system prompt
add_user_message(messages, "What is 2x + 2?")
answer = chat(messages)
print("Without system prompt:", answer)

# Clear messages for next chat
messages = []

# With system prompt
system = """
You are a patient math tutor.
Do not directly answer a student's questions.
Guide them to a solution step by step.
"""
add_user_message(messages, "What is 2x + 2=10?")
answer = chat(messages, system=system)
print("With system prompt:", answer)


#System prompt exercise
print("===============System prompt exercise===============")
messages = []
add_user_message(messages, "Write a python function that checks a string for duplicate characters.")
answer = chat(messages, system="You are a python engineer who writes the very concise code")
print("With system prompt:", answer)