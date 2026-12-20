"""List prices in USD per 1M tokens, used to estimate what each call would cost.

On a free plan you pay nothing; these numbers show the cost on a paid plan.
Sources (checked 2026-12-19):
  https://console.groq.com/docs/models
  https://ai.google.dev/gemini-api/docs/pricing
"""
from datetime import date

# model -> [(effective from, input price, output price)], oldest first
PRICES: dict[str, list[tuple[date, float, float]]] = {
    "openai/gpt-oss-120b": [(date.min, 0.33, 0.71)],
    "openai/gpt-oss-20b": [(date.min, 0.17, 0.36)],
    "qwen/qwen3.8-27b": [(date.min, 0.80, 4.00)],
    "gemini-3.5-flash-lite": [(date.min, 0.30, 2.50)],
    "gemini-3.8-flash": [(date.min, 0.75, 3.75), (date(2027, 1, 1), 1.50, 7.50)],
}

SOLVER_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
VISION_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
EXPLAINER_MODEL = "openai/gpt-oss-20b"


def cost_usd(model: str, input_tokens: int, output_tokens: int, on: date | None = None) -> float | None:
    """Return the list-price cost, or None when the model's price is unknown."""
    on = on or date.today()
    current = [p for p in PRICES.get(model, []) if p[0] <= on]
    if not current:
        return None
    _, input_price, output_price = current[-1]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
