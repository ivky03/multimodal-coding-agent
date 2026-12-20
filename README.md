# Multimodal Coding Agent

Give it a coding problem as text or as an image. A team of AI agents reads it, writes a Python solution, runs that solution in a sandbox and explains the result.

**Status:** in development. Work is tracked in this repo's issues.

## Planned design

| Step                           | Tool        |
| ------------------------------ | ----------- |
| Read the problem from an image | Gemini      |
| Write the solution             | Groq        |
| Run the code safely            | E2B sandbox |
| Explain the result             | Groq        |
| User interface                 | Streamlit   |

## Setup

You need Python 3.12 and free API keys from [Groq](https://console.groq.com/keys), [Google AI Studio](https://aistudio.google.com/apikey) and [E2B](https://e2b.dev/dashboard).

1. Clone the repo:

   ```bash
   git clone https://github.com/ivky03/multimodal-coding-agent.git
   cd multimodal-coding-agent
   ```

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Create your own `.env` file, then add your keys to it:

   ```bash
   cp .env.example .env
   ```

Never commit `.env`. It holds your private keys.
