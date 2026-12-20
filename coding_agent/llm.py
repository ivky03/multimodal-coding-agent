"""One traced entry point for all model calls: Groq for text, Gemini for images."""
import re
import time
from dataclasses import dataclass

import groq
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .pricing import cost_usd
from .tracing import Run

MAX_OUTPUT_TOKENS = 5000  # leaves room for the prompt inside Groq's free 8K tokens-per-minute limit
MAX_TRIES = 6
MAX_WAIT_SECONDS = 65
RETRYABLE = {429, 500, 502, 503, 504}


class LLMError(Exception):
    """A model call failed. The message is safe to show to the user."""


class BadAnswerError(LLMError):
    """The API worked, but the model's answer was unusable."""


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    truncated: bool


class LLM:
    def __init__(self, groq_key: str = "", gemini_key: str = "", sleep=time.sleep):
        self._groq = groq.Groq(api_key=groq_key, max_retries=0, timeout=120) if groq_key else None
        self._gemini = (
            genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=120_000)) if gemini_key else None
        )
        self._sleep = sleep

    def ask(self, run: Run, step: str, model: str, system: str, user: str, image: bytes | None = None) -> str:
        """Call the model, retry on rate limits, and record tokens, cost and latency."""
        is_gemini = model.startswith("gemini")
        with run.span(step, "llm", model) as span:
            span.input = f"[system]\n{system}\n\n[user]\n{user}" + ("\n\n[image attached]" if image else "")
            for attempt in range(1, MAX_TRIES + 1):
                start = time.perf_counter()
                try:
                    reply = self._call_gemini(model, system, user, image) if is_gemini else self._call_groq(model, system, user)
                    span.latency_ms = (time.perf_counter() - start) * 1000
                    break
                except (groq.APIError, genai_errors.APIError, OSError) as e:
                    span.latency_ms = (time.perf_counter() - start) * 1000
                    code = getattr(e, "status_code", None) or getattr(e, "code", None)
                    wait = _retry_after(e) or 2.0**attempt
                    if code not in RETRYABLE or attempt == MAX_TRIES or wait > MAX_WAIT_SECONDS:
                        raise LLMError(_explain(code, model)) from e
                    self._sleep(wait)
                    span.wait_ms += wait * 1000
                except LLMError:
                    raise
                except Exception as e:  # e.g. httpx connection errors raised by the Gemini client
                    raise LLMError(_explain(None, model)) from e
            span.input_tokens, span.output_tokens = reply.input_tokens, reply.output_tokens
            span.cost_usd = cost_usd(model, reply.input_tokens, reply.output_tokens)
            span.output = reply.text
            if reply.truncated:
                raise BadAnswerError(f"{model} hit the output limit before finishing. Try a simpler problem or another model.")
            if not reply.text:
                raise BadAnswerError(f"{model} returned an empty answer. Please try again.")
            return reply.text

    def _call_groq(self, model: str, system: str, user: str) -> Reply:
        if not self._groq:
            raise LLMError("A Groq API key is needed.")
        r = self._groq.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_completion_tokens=MAX_OUTPUT_TOKENS,
        )
        text = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()
        return Reply(text, r.usage.prompt_tokens, r.usage.completion_tokens, r.choices[0].finish_reason == "length")

    def _call_gemini(self, model: str, system: str, user: str, image: bytes | None) -> Reply:
        if not self._gemini:
            raise LLMError("A Gemini API key is needed to read images.")
        parts = [types.Part.from_text(text=user)]
        if image:
            parts.insert(0, types.Part.from_bytes(data=image, mime_type="image/png"))
        r = self._gemini.models.generate_content(
            model=model,
            contents=types.Content(role="user", parts=parts),
            config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=MAX_OUTPUT_TOKENS),
        )
        u = r.usage_metadata
        # Gemini reports thinking tokens separately but bills them as output.
        output = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
        truncated = bool(r.candidates) and r.candidates[0].finish_reason == types.FinishReason.MAX_TOKENS
        return Reply((r.text or "").strip(), u.prompt_token_count or 0, output, truncated)


def _retry_after(e: Exception) -> float | None:
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        pass
    match = re.search(r"retry in ([\d.]+)s", str(e))  # Gemini puts it in the message
    return float(match.group(1)) if match else None


def _explain(code: int | None, model: str) -> str:
    provider = "Gemini" if model.startswith("gemini") else "Groq"
    if code in (401, 403) or (code == 400 and provider == "Gemini"):
        return f"{provider} rejected the request. Check that your {provider} API key is valid."
    if code == 429:
        return f"{provider}'s rate limit for {model} is used up. Wait a while or pick another model."
    if code == 404:
        return f"{provider} does not offer {model} to your account."
    if code == 413:
        return f"The request is too large for your {provider} plan. Try a shorter problem."
    return f"Could not get an answer from {provider} (error {code or 'connection'}). Please try again."
