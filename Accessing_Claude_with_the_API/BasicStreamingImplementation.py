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

messages = []
# add_user_message(messages, "Write a 1 sentence description of a fake database")
#
# stream = client.messages.create(
#     model="claude-sonnet-4-6",
#     max_tokens=1000,
#     messages=messages,
#     stream=True
# )
#
# for event in stream:
#     print(event)

add_user_message(messages, "Write a 1 sentence description of a fake database")
with client.messages.stream(
        model=model,
        max_tokens=1000,
        messages=messages
) as stream:
    for text in stream.text_stream:
        # Send each chunk to your client
        pass

    # Get the complete message for database storage
    final_message = stream.get_final_message()
    print("Final Message : ", final_message)