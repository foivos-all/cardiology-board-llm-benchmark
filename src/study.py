"""Shared helpers for the analysis scripts: loading results, statistics, names.

Everything here reads outputs/results_all.csv (made by scripts/export_csv.py)
and makes no API calls.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "outputs" / "results_all.csv"
TABLES = ROOT / "analysis"
FIGURES = ROOT / "figures"

# Display names, in the order used in tables when nothing else sorts them.
NAMES = {
    "anthropic/claude-fable-5.2": "Claude Fable 5.2",
    "anthropic/claude-opus-5.5": "Claude Opus 5.5",
    "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "openai/gpt-6.3-astra": "GPT-6.3 Astra",
    "openai/gpt-6.2-sol": "GPT-6.2 Sol",
    "openai/gpt-6.1-terra": "GPT-6.1 Terra",
    "openai/gpt-6-luna": "GPT-6 Luna",
    "google/gemini-4-argon": "Gemini 4 Argon",
    "google/gemini-4-carbon": "Gemini 4 Carbon",
    "google/gemini-4-neon": "Gemini 4 Neon",
    "google/gemini-helium": "Gemini Helium",
    "deepseek/deepseek-v4.1-flash-1214": "DeepSeek V4.1 Flash",
    "qwen/qwen4-35b-a3b": "Qwen4 35B-A3B",
    "moonshotai/kimi-k3.1-pro": "Kimi K3.1 Pro",
    "z-ai/glm-5.4": "GLM-5.4",
    "minimax/minimax-m4": "MiniMax M4",
    "meta/muse-wonder": "Muse Wonder",
    "meta/muse-spark-open": "Muse Spark Open",
    "meta/muse-ember-1.1": "Muse Ember 1.1",
    "mistralai/mistral-large-4-0": "Mistral Large 4",
    "mistralai/mistral-5-flash": "Mistral 5 Flash",
    "mistralai/mistral-5-nano": "Mistral 5 Nano",
}

VENDOR_NAMES = {
    "anthropic": "Anthropic", "openai": "OpenAI", "google": "Google", "meta": "Meta",
    "mistralai": "Mistral", "deepseek": "DeepSeek", "qwen": "Qwen", "moonshotai": "Moonshot", "z-ai": "Zhipu",
    "minimax": "MiniMax",
}
# One colour per vendor.
VENDOR_COLORS = {
    "openai": "#1F5FE0", "anthropic": "#E0312F", "google": "#EE8A12", "meta": "#12A39A",
    "mistralai": "#8E3FC4", "deepseek": "#4A5A6A", "qwen": "#9C6B3F", "moonshotai": "#D63C9A",
    "z-ai": "#6BAF2E", "minimax": "#2B2B2B",
}
VENDOR_ORDER = ["openai", "anthropic", "google", "meta", "mistralai", "deepseek", "qwen", "moonshotai", "z-ai",
                "minimax"]
OPEN_WEIGHT = {"deepseek", "qwen", "moonshotai", "z-ai", "minimax"}


def name(slug):
    return NAMES.get(slug, slug.split("/")[-1])


def vendor(slug):
    return slug.split("/")[0]


def color(slug):
    return VENDOR_COLORS.get(vendor(slug), "#8A929B")


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def mcnemar(a, b):
    """Exact McNemar test on two paired 0/1 arrays. Returns (b_only, a_only, p)."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    a_only = int((a & ~b).sum())
    b_only = int((~a & b).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else binomtest(a_only, n, 0.5).pvalue
    return a_only, b_only, p


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def load(tag="run1", path=RESULTS, common=True):
    """Final records for one run, as a DataFrame with one row per (model, question).

    Failed calls are dropped (they are not answers) and reported. With
    common=True only questions that every model has answered are kept, so that
    every model is scored on the same set; while a run is still going this keeps
    the comparison fair, and once it is complete it changes nothing unless a
    call failed for good.
    """
    if not Path(path).exists():
        sys.exit(f"{path} not found: run scripts/export_csv.py first")
    df = pd.read_csv(path, low_memory=False)
    df = df[df["tag"] == tag].copy()
    if df.empty:
        sys.exit(f"no rows for tag {tag!r} in {path}")
    failed = df[df["status"] != "answered"]
    if len(failed):
        print(f"note: {len(failed)} calls never succeeded and are left out: "
              + ", ".join(f"{name(m)} {n}" for m, n in failed["model"].value_counts().items()))
    df = df[df["status"] == "answered"].copy()
    df["correct"] = df["correct"].astype(bool)
    df["unanswered"] = df["pred"].eq("?")
    df["truncated"] = df["truncated"].astype(str).str.lower().eq("true")
    df["has_figure"] = df["has_figure"].astype(str).str.lower().eq("true")
    df["cost"] = pd.to_numeric(df["cost"], errors="coerce").fillna(0.0)
    for c in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "wall_s",
              "or_latency_ms", "or_generation_time_ms"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    n_models = df["model"].nunique()
    per_q = df.groupby("id")["model"].nunique()
    total_q = per_q.size
    if common:
        keep = per_q[per_q == n_models].index
        if len(keep) < total_q:
            print(f"note: scoring on the {len(keep)} questions all {n_models} models have answered "
                  f"(of {total_q} seen); the run is incomplete or some calls failed")
        df = df[df["id"].isin(keep)]
    return df


def wide(df, col="correct"):
    """Question x model matrix of one column (for paired comparisons)."""
    return df.pivot(index="id", columns="model", values=col)


# Module names come from spreadsheet tab names, which are cut at 31 characters
# and carry two typos; these are the full names for tables and figures.
MODULES = {
    ("accsap", 1): "Arrhythmias",
    ("accsap", 2): "Coronary artery disease",
    ("accsap", 3): "Heart failure & cardiomyopathy",
    ("accsap", 4): "Valvular disease",
    ("accsap", 5): "Pericardial disease",
    ("accsap", 6): "Congenital heart disease",
    ("accsap", 7): "Vascular diseases",
    ("accsap", 8): "Systemic hypertension",
    ("accsap", 9): "Pulmonary circulation",
    ("accsap", 10): "Systemic disorders affecting the heart",
    ("accsap", 11): "Miscellaneous topics",
    ("cathsap", 1): "Case selection & management",
    ("cathsap", 2): "Procedural techniques I",
    ("cathsap", 3): "Procedural techniques II",
    ("cathsap", 4): "Complications",
    ("cathsap", 5): "Catheter-based management",
    ("cathsap", 6): "Basic science",
    ("cathsap", 7): "Anatomy",
    ("cathsap", 8): "Pharmacology",
    ("cathsap", 9): "Cardiac imaging & assessment",
    ("cathsap", 10): "Miscellaneous topics",
}


def module_number(m):
    head = str(m).split(".", 1)[0].strip()
    return int(head) if head.isdigit() else None


def module_label(bank, m):
    """('accsap', '3. Heart Failure & Cardiomyo...') -> 'ACCSAP 3 Heart failure & cardiomyopathy'"""
    n = module_number(m)
    return f"{bank.upper()} {n} {MODULES.get((bank, n), str(m))}"


def spread(xs, ys, gap, xwin):
    """Label y-positions nudged apart so neighbours within `xwin` (in x units)
    are at least `gap` apart. Returns a list in the input order."""
    ys = [float(y) for y in ys]
    for _ in range(300):
        moved = False
        for i in range(len(ys)):
            for j in range(i + 1, len(ys)):
                if abs(xs[i] - xs[j]) < xwin and abs(ys[i] - ys[j]) < gap:
                    push = (gap - abs(ys[i] - ys[j])) / 2 + 0.01
                    if ys[i] >= ys[j]:
                        ys[i] += push; ys[j] -= push
                    else:
                        ys[i] -= push; ys[j] += push
                    moved = True
        if not moved:
            break
    return ys
