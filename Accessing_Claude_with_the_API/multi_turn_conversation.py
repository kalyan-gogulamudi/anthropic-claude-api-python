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

def chat(messages):
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        messages=messages,
    )
    return message.content[0].text



# Start with an empty message list
messages = []

# Add the initial user question
add_user_message(messages, "Define quantum computing in one sentence")

# Get Claude's response
answer = chat(messages)
print("answer :",answer)

# Add Claude's response to the conversation history
add_assistant_message(messages, answer)
print("add_assistant_message",add_assistant_message)
# Add a follow-up question
add_user_message(messages, "Write another sentence")
print("add_user_message",add_user_message)

# Get the follow-up response with full context
final_answer = chat(messages)
print(final_answer)


#chat bot
messages = []


while True:
    user_input = input("> ")
    print(">", user_input)

    add_user_message( messages, user_input)
    answer = chat(messages)
    add_assistant_message(messages, answer)
    print("---------")
    print(answer)
    print("---------")