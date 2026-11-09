"""Price the full RAG arms from live OpenRouter prices and measured token counts."""

import json
import urllib.request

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

RESPONDERS = [
    "anthropic/claude-opus-5.5",
    "anthropic/claude-sonnet-5.5",
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6.1-sol",
    "openai/gpt-6.1-terra",
    "openai/gpt-6-luna",
    "google/gemini-3.8-flash",
    "google/gemini-3.5-flash-lite",
]
REVIEWER_MAP = {
    "anthropic/claude-opus-5.5": "openai/gpt-6.1-sol",
    "anthropic/claude-sonnet-5.5": "openai/gpt-6.1-terra",
    "anthropic/claude-haiku-5.5": "openai/gpt-6.1-sol",
    "openai/gpt-6.1-sol": "anthropic/claude-opus-5.5",
    "openai/gpt-6.1-terra": "anthropic/claude-sonnet-5.5",
    "openai/gpt-6-luna": "anthropic/claude-sonnet-5.5",
    "google/gemini-3.8-flash": "openai/gpt-6.1-sol",
    "google/gemini-3.5-flash-lite": "openai/gpt-6.1-terra",
}
JUDGE = "x-ai/grok-4.7"


def cost(model, tin, tout):
    pin, pout = PRICES[model]
    return tin / 1e6 * pin + tout / 1e6 * pout


def main():
    # measured on real pilot calls
    MCQ_IN, MCQ_OUT = 1229, 40
    # reviewer sees question+options+context+draft, writes a critique plus a letter
    REV_IN, REV_OUT = 1400, 150
    # judge sees question+options+eight short reviews, writes a letter + rationale
    JUDGE_IN, JUDGE_OUT = 1100, 80

    print(f"{'model':32s} {'$/1k calls':>11s}")
    for m in RESPONDERS:
        print(f"  {m:30s} {cost(m, MCQ_IN, MCQ_OUT) * 1000:10.2f}")

    for n_items, label in ((286, "pilot 286"), (828, "full 828")):
        mcq = sum(cost(m, MCQ_IN, MCQ_OUT) * n_items for m in RESPONDERS)
        rev = sum(cost(REVIEWER_MAP[m], REV_IN, REV_OUT) for m in RESPONDERS) * n_items
        jud = cost(JUDGE, JUDGE_IN, JUDGE_OUT) * 2 * n_items
        print(f"\n{label}:")
        print(f"  MCQ arm (8 models x {n_items})           ${mcq:8.2f}")
        print(f"  council reviewers (8 x {n_items})        ${rev:8.2f}")
        print(f"  council judges (2 x {n_items})           ${jud:8.2f}")
        print(f"  council arm total                       ${rev + jud:8.2f}")
        print(f"  EVERYTHING (MCQ + council)              ${mcq + rev + jud:8.2f}")
        print(f"  same, OpenRouter batch (50% off)        ${(mcq + rev + jud) * 0.5:8.2f}")


if __name__ == "__main__":
    main()
