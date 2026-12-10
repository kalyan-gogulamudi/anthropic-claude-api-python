import anthropic
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
print("API Key loaded:", api_key[:10] if api_key else "NOT FOUND")

client = anthropic.Anthropic(api_key=api_key)
model="claude-sonnet-4-6"

def add_user_message(messages, text):
    user_message = {"role": "user", "content": text}
    messages.append(user_message)

def add_assistant_message(messages, text):
    assistant_message = {"role": "assistant", "content": text}
    messages.append(assistant_message)

def chat(messages):
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        messages=messages,
    )
    return message.content[0].text



messages = []

add_user_message(messages, "Generate a very short event bridge rule as json. Respond with only valid JSON, no extra text.")
add_assistant_message(messages, "")

text = chat(messages)
print(text)