# LangGraph Examples — Beginner Guide

This repository contains two small example scripts that demonstrate using Google Generative AI with LangChain-style agents:

- `single-agent.py` — simple agent with one tool and streaming output.
- `multi-agent.py` — supervisor routing between two specialized agents using a state graph.

## Prerequisites

- Python 3.10 or newer
- A Google Cloud project with the Generative AI (GenAI) API enabled and an API key (billing enabled).

## Quick Setup (Linux / macOS)

1. Create a virtual environment:

```bash
python -m venv .venv
```

2. Activate the environment:

```bash
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file from the example and add your API key:

```bash
cp .env.example .env
# then edit .env and add your key
```

On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# edit .env
```

## Running the examples

Run the single-agent example:

```bash
python single-agent.py
```

Run the multi-agent example:

```bash
python multi-agent.py
```

## What to expect

- `single-agent.py` will stream updates from the agent; look for printed steps and final answer.
- `multi-agent.py` will run two short tasks: a math task and a writing task, printing the final answers.

## Troubleshooting

- If you see `ModuleNotFoundError`, ensure you installed dependencies with `pip install -r requirements.txt` while the virtualenv is activated.
- If API requests fail, verify your `GOOGLE_API_KEY` is correct and that the GenAI API is enabled in your Google Cloud project with billing.
- Ensure the `.env` file is in the repository root (same folder as the scripts).

## Notes for learning

- Read through `single-agent.py` and `multi-agent.py` to see how LLMs, tools, agents, and routing are wired together.
- Try changing the example prompts and system prompts to observe different behaviors.
