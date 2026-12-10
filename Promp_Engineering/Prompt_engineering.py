import anthropic
from dotenv import load_dotenv
import os
import json
from statistics import mean
from datetime import datetime

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
print("API Key loaded:", api_key[:10] if api_key else "NOT FOUND")

client = anthropic.Anthropic(api_key=api_key)
model = "claude-sonnet-4-6"


def add_user_message(messages, text):
    """Add user message to conversation"""
    user_message = {"role": "user", "content": text}
    messages.append(user_message)


def chat(messages, system=None, temperature=1.0):
    """Send a message to Claude and get response"""
    params = {
        "model": model,
        "max_tokens": 2000,
        "messages": messages,
        "temperature": temperature
    }
    if system:
        params["system"] = system

    response = client.messages.create(**params)
    return response.content[0].text


def extract_json(text):
    """Extract JSON from markdown code blocks"""
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()
    return text


# ==============================================================================
# EVALUATOR CLASS
# ==============================================================================

class PromptEvaluator:
    """Evaluator for prompt engineering"""

    def __init__(self):
        self.client = client
        self.model = model

    def generate_dataset(self, task_description, prompt_inputs_spec, output_file="dataset.json", num_cases=3):
        """
        Generate a dataset of test cases for prompt evaluation

        Args:
            task_description: Description of the task
            prompt_inputs_spec: Dict mapping input variable names to descriptions
            output_file: File to save dataset
            num_cases: Number of test cases to generate
        """
        # Build the spec description
        spec_description = "\n".join([
            f"- {key}: {desc}"
            for key, desc in prompt_inputs_spec.items()
        ])

        prompt = f"""
Generate {num_cases} diverse test cases for this task: "{task_description}"

The test cases should vary the following inputs:
{spec_description}

Return ONLY a JSON array of test cases:
```json
[
  {{
    {', '.join([f'"{key}": "example value"' for key in prompt_inputs_spec.keys()])}
  }}
]
```

Make the test cases diverse and realistic. Include variety in:
- Different goals (muscle gain, weight loss, endurance, etc.)
- Different body types (different heights/weights)
- Different dietary restrictions (vegetarian, vegan, gluten-free, none, etc.)
"""

        messages = []
        add_user_message(messages, prompt)
        response = chat(messages)
        response = extract_json(response)

        dataset = json.loads(response)

        # Save to file
        with open(output_file, 'w') as f:
            json.dump(dataset, f, indent=2)

        print(f"✓ Generated {len(dataset)} test cases")
        print(f"✓ Dataset saved to {output_file}")

        return dataset


# ==============================================================================
# PROMPT TEMPLATES
# ==============================================================================

def run_prompt_baseline(prompt_inputs):
    """Baseline prompt - simple and direct"""
    prompt = f"""
What should this person eat?

- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}
"""

    messages = []
    add_user_message(messages, prompt)
    return chat(messages)


def run_prompt_detailed(prompt_inputs):
    """Detailed prompt with specific requirements"""
    prompt = f"""
Create a 1-day meal plan for an athlete with these details:

- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}

Requirements:
- Provide breakfast, lunch, dinner, and 2 snacks
- Include macronutrient breakdown (protein, carbs, fats)
- Specify portion sizes
- Ensure meals align with the athlete's goal
- Respect dietary restrictions
- Keep it practical and easy to prepare
"""

    messages = []
    add_user_message(messages, prompt)
    return chat(messages)


def run_prompt_structured(prompt_inputs):
    """Structured prompt with XML formatting"""
    prompt = f"""
<task>Create a compact 1-day meal plan for an athlete</task>

<athlete_profile>
<height>{prompt_inputs["height"]}</height>
<weight>{prompt_inputs["weight"]}</weight>
<goal>{prompt_inputs["goal"]}</goal>
<restrictions>{prompt_inputs["restrictions"]}</restrictions>
</athlete_profile>

<requirements>
- 5 meals: breakfast, snack, lunch, snack, dinner
- Include total calories and macros
- All meals must respect dietary restrictions
- Optimize for the stated goal
</requirements>

Provide a clear, actionable meal plan.
"""

    messages = []
    add_user_message(messages, prompt)
    return chat(messages)


def run_prompt_role_based(prompt_inputs):
    """Role-based prompt"""
    prompt = f"""
You are a certified sports nutritionist with 15 years of experience working with professional athletes.

Create a 1-day meal plan for your client:

Athlete Profile:
- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}

Provide a professional, evidence-based meal plan that will help them achieve their goal.
"""

    messages = []
    add_user_message(messages, prompt)
    return chat(messages)


def run_prompt_chain_of_thought(prompt_inputs):
    """Chain-of-thought prompt"""
    prompt = f"""
Create a 1-day meal plan for an athlete. First, analyze their needs, then provide the plan.

Athlete Details:
- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}

Step 1: Calculate their estimated caloric needs based on height, weight, and goal
Step 2: Determine optimal macro distribution for their goal
Step 3: Consider dietary restrictions
Step 4: Create the meal plan

Provide your analysis and then the final meal plan.
"""

    messages = []
    add_user_message(messages, prompt)
    return chat(messages)


# Map of all prompts to test
PROMPT_TEMPLATES = {
    "baseline": run_prompt_baseline,
    "detailed": run_prompt_detailed,
    "structured": run_prompt_structured,
    "role_based": run_prompt_role_based,
    "chain_of_thought": run_prompt_chain_of_thought
}


# ==============================================================================
# EVALUATION
# ==============================================================================

def evaluate_meal_plan(meal_plan, test_case):
    """Evaluate a meal plan using Claude as a judge"""
    eval_prompt = f"""
You are an expert sports nutritionist. Evaluate this meal plan.

**Athlete Profile:**
- Height: {test_case["height"]}
- Weight: {test_case["weight"]}
- Goal: {test_case["goal"]}
- Dietary restrictions: {test_case["restrictions"]}

**Generated Meal Plan:**
{meal_plan}

Evaluate on these criteria (score 1-10 for each):
1. **Appropriateness**: Does it match the athlete's goal and needs?
2. **Nutrition Quality**: Is it nutritionally balanced and complete?
3. **Practicality**: Is it realistic and easy to follow?
4. **Restrictions Compliance**: Does it respect dietary restrictions?
5. **Completeness**: Does it cover all meals for the day?

Return ONLY this JSON:
```json
{{
  "appropriateness": <1-10>,
  "nutrition_quality": <1-10>,
  "practicality": <1-10>,
  "restrictions_compliance": <1-10>,
  "completeness": <1-10>,
  "overall_score": <average>,
  "strengths": ["strength1", "strength2"],
  "weaknesses": ["weakness1", "weakness2"],
  "reasoning": "Brief explanation"
}}
```
"""

    messages = []
    add_user_message(messages, eval_prompt)
    response = chat(messages, temperature=0.3)
    response = extract_json(response)

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        return {
            "appropriateness": 0,
            "nutrition_quality": 0,
            "practicality": 0,
            "restrictions_compliance": 0,
            "completeness": 0,
            "overall_score": 0,
            "strengths": [],
            "weaknesses": ["Evaluation failed"],
            "reasoning": "Error parsing evaluation"
        }


def test_prompt_on_case(prompt_name, prompt_function, test_case):
    """Test a single prompt on a single test case"""
    print(f"  Testing '{prompt_name}' prompt...")

    # Generate meal plan
    meal_plan = prompt_function(test_case)

    # Evaluate
    evaluation = evaluate_meal_plan(meal_plan, test_case)

    print(f"    Score: {evaluation['overall_score']:.1f}/10")

    return {
        "meal_plan": meal_plan,
        "evaluation": evaluation,
        "score": evaluation['overall_score']
    }


def run_full_evaluation(dataset, prompt_templates):
    """Run complete evaluation"""
    print(f"\n{'#' * 70}")
    print(f"PROMPT EVALUATION")
    print(f"Testing {len(prompt_templates)} prompts on {len(dataset)} test cases")
    print(f"{'#' * 70}\n")

    all_results = []
    prompt_scores = {name: [] for name in prompt_templates.keys()}

    for i, test_case in enumerate(dataset, 1):
        print(f"\n[Test Case {i}/{len(dataset)}]")
        print(f"Height: {test_case['height']} | Weight: {test_case['weight']}")
        print(f"Goal: {test_case['goal']} | Restrictions: {test_case['restrictions']}")
        print("-" * 70)

        case_results = {}

        for prompt_name, prompt_function in prompt_templates.items():
            result = test_prompt_on_case(prompt_name, prompt_function, test_case)
            case_results[prompt_name] = result
            prompt_scores[prompt_name].append(result['score'])

        # Find best for this case
        best = max(case_results.items(), key=lambda x: x[1]['score'])
        print(f"\n  🏆 Best: {best[0]} ({best[1]['score']:.1f}/10)")

        all_results.append({
            "test_case": test_case,
            "results": case_results
        })

    # Calculate averages
    prompt_averages = {
        name: mean(scores) if scores else 0
        for name, scores in prompt_scores.items()
    }

    # Rank prompts
    ranked = sorted(prompt_averages.items(), key=lambda x: x[1], reverse=True)

    print(f"\n{'=' * 70}")
    print(f"FINAL RANKINGS")
    print(f"{'=' * 70}")

    for rank, (name, avg) in enumerate(ranked, 1):
        scores = prompt_scores[name]
        print(f"{rank}. {name:20s} | Avg: {avg:.2f}/10 | "
              f"Range: {min(scores):.1f}-{max(scores):.1f}")

    print(f"{'=' * 70}\n")

    return {
        "all_results": all_results,
        "prompt_averages": prompt_averages,
        "ranking": ranked,
        "winner": ranked[0][0],
        "winner_score": ranked[0][1]
    }


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print("🚀 Meal Plan Prompt Evaluation Starting...\n")

    # Initialize evaluator
    evaluator = PromptEvaluator()

    # Step 1: Generate dataset
    print("Step 1: Generating test dataset...")
    dataset = evaluator.generate_dataset(
        task_description="Write a compact, concise 1 day meal plan for a single athlete",
        prompt_inputs_spec={
            "height": "Athlete's height in cm",
            "weight": "Athlete's weight in kg",
            "goal": "Goal of the athlete",
            "restrictions": "Dietary restrictions of the athlete"
        },
        output_file="dataset.json",
        num_cases=3
    )

    print("\nGenerated test cases:")
    for i, case in enumerate(dataset, 1):
        print(f"{i}. {case['height']} | {case['weight']} | {case['goal']} | {case['restrictions']}")

    # Step 2: Run evaluation
    print("\nStep 2: Running prompt evaluation...")
    results = run_full_evaluation(dataset, PROMPT_TEMPLATES)

    # Step 3: Save results
    final_report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": dataset,
        "evaluation_results": results,
        "winner": results['winner'],
        "winner_score": results['winner_score']
    }

    with open('meal_plan_evaluation_report.json', 'w') as f:
        json.dump(final_report, f, indent=2)

    print(f"✓ Full report saved to meal_plan_evaluation_report.json")
    print(f"\n🎉 Winner: '{results['winner']}' with score {results['winner_score']:.2f}/10")
    print("\n✅ Evaluation Complete!")