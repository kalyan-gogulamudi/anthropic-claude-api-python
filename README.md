# Anthropic Claude API — Python Implementation

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Anthropic API](https://img.shields.io/badge/Anthropic-Claude%20API-black)
![Focus](https://img.shields.io/badge/Focus-LLM%20Integration%20%26%20Prompt%20Engineering-informational)

Hands-on Python implementations demonstrating **Anthropic Claude API** integration, real-time token streaming, and structured prompt engineering workflows.

---

## Key Topics Covered

* **Accessing Claude with the API:** Initializing the `anthropic` Python client, configuring model parameters (`model`, `max_tokens`, `temperature`), and handling synchronous message responses.
* **Real-Time Response Streaming:** Implementing streaming event handlers (`BasicStreamingImplementation.py`) for low-latency output.
* **Prompt Engineering:** Designing system prompts, few-shot templates, structured output formatting, and reliable prompt evaluation patterns.
* **Secure Credential Management:** Loading API keys via `.env` and `python-dotenv` with `.gitignore` protection.

---

## Project Structure

```text
anthropic-claude-api-python/
├── Accessing_Claude_with_the_API/
│   └── BasicStreamingImplementation.py   # Real-time streaming implementation using the Claude API
├── Prompt_Engineering/                   # Structured prompt templates and engineering workflows
├── .gitignore                            # Excludes .env, .idea/, .venv/, and __pycache__/
└── README.md                             # Project documentation

```

---

## Prerequisites

* **Python 3.9** or higher
* An active API key from the [Anthropic Console](https://console.anthropic.com/)

---

## Setup & Usage

1. **Clone the repository:**
```bash
git clone [https://github.com/kalyan-gogulamudi/anthropic-claude-api-python.git](https://github.com/kalyan-gogulamudi/anthropic-claude-api-python.git)
cd anthropic-claude-api-python

```


2. **Create and activate a virtual environment:**
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

```


3. **Install required dependencies:**
```bash
pip install anthropic python-dotenv

```


4. **Configure your environment variable:**
Create a `.env` file in the project root and add your API key:
```env
ANTHROPIC_API_KEY=your_anthropic_api_key_here

```


5. **Run an example script:**
```bash
python Accessing_Claude_with_the_API/BasicStreamingImplementation.py

```



---

## Certification

* **Claude with the Anthropic API** — Completed by **Kalyan Kumar Gogulamudi** (Issued by Anthropic)

```
