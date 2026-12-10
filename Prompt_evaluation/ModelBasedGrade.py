import anthropic
from dotenv import load_dotenv
import os
import json
from statistics import mean

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
print("API Key loaded:", api_key[:10] if api_key else "NOT FOUND")

client = anthropic.Anthropic(api_key=api_key)
model = "claude-sonnet-4-6"


def add_user_message(messages, text):
    user_message = {"role": "user", "content": text}
    messages.append(user_message)


def add_assistant_message(messages, text):
    assistant_message = {"role": "assistant", "content": text}
    messages.append(assistant_message)


def chat(messages, system=None, temperature=1.0, stop_sequences=[]):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        "temperature": temperature
    }
    if system:
        params["system"] = system
    if stop_sequences:
        params["stop_sequences"] = stop_sequences

    response = client.messages.create(**params)
    return response.content[0].text


def grade_by_model(test_case, output):
    # Create evaluation prompt with actual values
    eval_prompt = f"""
You are an expert code reviewer. Evaluate this AI-generated solution.

Task: {test_case.get('task', 'N/A')}
Solution: {output}

Provide your evaluation as a structured JSON object with:
- "strengths": An array of 1-3 key strengths
- "weaknesses": An array of 1-3 key areas for improvement  
- "reasoning": A concise explanation of your assessment
- "score": A number between 1-10

Return ONLY the JSON object, nothing else.
"""

    messages = []
    add_user_message(messages, eval_prompt)
    # Removed prefill - claude-sonnet-4-6 doesn't support it

    eval_text = chat(messages)

    # Extract JSON from response if wrapped in markdown
    if "```json" in eval_text:
        eval_text = eval_text.split("```json")[1].split("```")[0].strip()
    elif "```" in eval_text:
        eval_text = eval_text.split("```")[1].split("```")[0].strip()

    return json.loads(eval_text)


def run_prompt(test_case):
    """Generate a solution for the given test case"""
    task = test_case.get('task', '')

    prompt = f"""
Generate a solution for this task:

{task}

Provide only the code/JSON/regex solution, without explanation.
"""

    messages = []
    add_user_message(messages, prompt)

    return chat(messages)


def run_test_case(test_case):
    output = run_prompt(test_case)

    # Grade the output
    model_grade = grade_by_model(test_case, output)
    score = model_grade["score"]
    reasoning = model_grade["reasoning"]

    return {
        "output": output,
        "test_case": test_case,
        "score": score,
        "reasoning": reasoning
    }


def run_eval(dataset):
    results = []

    for test_case in dataset:
        result = run_test_case(test_case)
        results.append(result)

    average_score = mean([result["score"] for result in results])
    print(f"Average score: {average_score}")

    return results