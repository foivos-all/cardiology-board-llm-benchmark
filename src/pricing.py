"""List prices and a token estimator, shared by every cost calculation.

OpenRouter reports account-wide usage only, so per-call spend is reconstructed
from the prompt and response text held in the result files. Token counts are
estimated at four characters per token, which is close for English prose and the
JSON-ish review blocks the judge reads.
"""

PRICES = {
    "anthropic/claude-opus-5.5": (4.0, 20.0),
    "anthropic/claude-sonnet-5.5": (2.0, 10.0),
    "anthropic/claude-haiku-5.5": (0.1, 0.5),
    "openai/gpt-6.1-sol": (2.0, 10.0),
    "openai/gpt-6.1-terra": (1.0, 5.0),
    "openai/gpt-6-luna": (0.1, 0.5),
    "google/gemini-3.8-flash": (0.825, 4.125),
    "google/gemini-3.5-flash-lite": (0.3, 2.5),
    "x-ai/grok-4.7": (2.0, 6.0),
}

# USD per million tokens, (input, output)
USD_PER_MTOK = PRICES


def tok(text):
    """Tokens in a piece of text, at four characters per token."""
    return max(1, round(len(text) / 4))


def short(model):
    return model.removeprefix("openrouter/").rsplit("/", 1)[-1]


def cost(model, tin, tout):
    """USD for one call, given token counts."""
    pin, pout = PRICES[model.removeprefix("openrouter/")]
    return tin / 1e6 * pin + tout / 1e6 * pout


def message_tokens(messages):
    """Prompt tokens for a litellm-style message list."""
    return sum(tok(m["content"]) for m in messages)
