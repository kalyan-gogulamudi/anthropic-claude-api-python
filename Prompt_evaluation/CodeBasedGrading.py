import anthropic
from dotenv import load_dotenv
import os
import json
import ast
import re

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


def generate_dataset():
    prompt = """
Generate an evaluation dataset for a prompt evaluation. The dataset will be used to evaluate prompts that generate Python, JSON, or Regex specifically for AWS-related tasks. Generate an array of JSON objects, each representing task that requires Python, JSON, or a Regex to complete.

Example output:
```json
[
  {
    "task": "Description of task",
    "format": "json" or "python" or "regex"
  },
  ...additional
]
```

* Focus on tasks that can be solved by writing a single Python function, a single JSON object, or a single regex
* Focus on tasks that do not require writing much code

Please generate 3 objects and return ONLY the JSON array, nothing else.
"""

    messages = []
    add_user_message(messages, prompt)
    text = chat(messages)

    # Extract JSON from response if it's wrapped in markdown
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    return json.loads(text)


def validate_json(text):
    try:
        json.loads(text.strip())
        return 10
    except json.JSONDecodeError:
        return 0


def validate_python(text):
    try:
        ast.parse(text.strip())
        return 10
    except SyntaxError:
        return 0


def validate_regex(text):
    try:
        re.compile(text.strip())
        return 10
    except re.error:
        return 0


def grade_syntax(output, test_case):
    """Grade the syntax validity based on format type"""
    format_type = test_case.get('format', '').lower()

    if format_type == 'json':
        return validate_json(output)
    elif format_type == 'python':
        return validate_python(output)
    elif format_type == 'regex':
        return validate_regex(output)
    else:
        return 0


def grade_by_model(test_case, output):
    """Grade output using Claude"""
    eval_prompt = f"""
You are an expert code reviewer. Evaluate this AI-generated solution.

Task: {test_case.get('task', 'N/A')}
Format: {test_case.get('format', 'N/A')}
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
    format_type = test_case.get('format', '')

    prompt = f"""
Generate a solution for this task:

Task: {task}
Format: {format_type}

Provide only the {format_type} solution, without explanation.
"""

    messages = []
    add_user_message(messages, prompt)

    return chat(messages)


def run_test_case(test_case):
    """Run a single test case and return results"""
    output = run_prompt(test_case)

    # Grade the output
    model_grade = grade_by_model(test_case, output)
    model_score = model_grade["score"]
    syntax_score = grade_syntax(output, test_case)

    score = (model_score + syntax_score) / 2

    return {
        "output": output,
        "test_case": test_case,
        "model_score": model_score,
        "syntax_score": syntax_score,
        "final_score": score,
        "reasoning": model_grade.get("reasoning", "")
    }


# Main execution
if __name__ == "__main__":
    dataset = generate_dataset()
    print("Generated dataset:")
    print(json.dumps(dataset, indent=2))

    with open('dataset.json', 'w') as f:
        json.dump(dataset, f, indent=2)

    print("\nDataset saved to dataset.json")