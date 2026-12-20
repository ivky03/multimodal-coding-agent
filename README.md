# Coding Agent Lab

Give it a coding problem as text or as a screenshot. A team of AI agents reads it, writes a Python solution, runs it in a sandbox, repairs it if it fails, and explains the result. Every step is traced, so you can see what each model did, how long it took and what it would cost.

![Solving a problem from an image](docs/solve.png)

**[Watch the 32-second demo](docs/demo.mp4)** (no sound)

## What it does

- **Solve:** text, an image, or both. Failed code goes back to the model with the real error, up to three times.
- **Traces:** a timeline of every model call and code run, with inputs, outputs, tokens, latency and cost.
- **Costs:** estimated cost by model, by step and by day, plus the cost per 1,000 runs.
- **Evals:** compares models on eight problems, graded by hidden tests.

![The trace of one run](docs/traces.png)

![Cost analysis](docs/costs.png)

## How it works

```mermaid
flowchart LR
    I[Image] --> V[Vision agent<br>Gemini] --> S
    T[Text] --> S[Solver agent<br>Groq]
    S --> B[Sandbox<br>Docker or E2B]
    B -- failed --> S
    B -- passed, or no repairs left --> E[Explainer agent<br>Groq]
    V & S & B & E -.-> D[(SQLite traces)]
    D --> P[Traces, Costs, Evals]
```

| File | Job |
|---|---|
| `app.py` | Streamlit pages |
| `coding_agent/ui.py`, `.streamlit/config.toml` | Styles and theme |
| `coding_agent/pipeline.py` | The agents, their prompts and the repair loop |
| `coding_agent/llm.py` | All model calls: retries, token counts, errors |
| `coding_agent/sandbox.py` | Runs generated code in Docker or E2B |
| `coding_agent/tracing.py` | Saves runs and steps to SQLite |
| `coding_agent/pricing.py` | Model prices |
| `coding_agent/evals.py`, `eval_cases.json` | Eval runner and problems |

## Setup

You need Python 3.12 and free API keys from [Groq](https://console.groq.com/keys) and [Google AI Studio](https://aistudio.google.com/apikey). To run the generated code you also need either [Docker Desktop](https://www.docker.com/products/docker-desktop/) running or an [E2B](https://e2b.dev/dashboard) API key. E2B is used when its key is set.

```bash
git clone https://github.com/ivky03/multimodal-coding-agent.git
cd multimodal-coding-agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Add your keys to `.env`, then start the app:

```bash
streamlit run app.py
```

Never commit `.env`. It holds your private keys.

## Evals

Each model solves the same problems, and its code is graded by tests it never sees. One run on 19 December 2026, with one repair allowed:

| Model | Passed | Cost per solved problem |
|---|---|---|
| `openai/gpt-oss-120b` | 8 of 8 | $0.00112 |
| `openai/gpt-oss-20b` | 7 of 8 | $0.00115 |
| `qwen/qwen3.8-27b` | 6 of 7 | $0.00533 |

One Qwen problem hit the free plan's rate limit and was not graded. This is a single run of a small set, so small differences may be chance. Answers are limited to 5,000 output tokens, and running out counts as a failure.

![Eval results](docs/evals.png)

## Good to know

- **Costs are estimates** at list price, from token counts. On the free plans you pay nothing. Sandbox costs are not included. Prices change, so check `pricing.py` now and then.
- **Traces stay on your computer** in `data/traces.db`, which Git ignores. They contain your prompts and the model's answers, but not your images or API keys.
- **Generated code** gets no internet access and is stopped after 30 seconds.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests never call a paid or rate-limited service. Docker tests are skipped when Docker is not running.
