"""Figures for the retrieval arm.

Two panels:
  rag_delta_by_model     per-model baseline vs RAG accuracy, paired
  rag_item_distribution  how many of the eight models were correct per item
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import plotstyle as ps  # noqa: E402
from council_analysis import mcnemar_exact  # noqa: E402

OUT = Path("outputs/figures")


def load(path):
    out = defaultdict(dict)
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        try:
            if float(r.get("latency_total_s") or -1) < 0:
                continue
        except ValueError:
            continue
        out[r["responder"]][r["id"]] = int(r["correct"]) == 1
    return out


base = load("outputs/mcq_graded_regraded.csv")
rag = load("outputs/mcq_graded_ragfull.csv")

models = sorted(base, key=lambda m: -sum(base[m].values()) / len(base[m]))

DISPLAY = {
    "gpt-6.1-sol": "GPT-6.1-sol",
    "gpt-6.1-terra": "GPT-6.1-terra",
    "gpt-6-luna": "GPT-6-luna",
    "claude-opus-5.5": "Claude Opus 5.5",
    "claude-sonnet-5.5": "Claude Sonnet 5.5",
    "claude-haiku-5.5": "Claude Haiku 5.5",
    "gemini-3.8-flash": "Gemini 3.8-flash",
    "gemini-3.5-flash-lite": "Gemini 3.5-flash-lite",
}
labels = [DISPLAY.get(m.rsplit("/", 1)[-1], m.rsplit("/", 1)[-1]) for m in models]
rows = []
for m in models:
    common = sorted(set(base[m]) & set(rag[m]))
    b = sum(base[m][q] for q in common)
    g = sum(rag[m][q] for q in common)
    fix = sum(1 for q in common if not base[m][q] and rag[m][q])
    brk = sum(1 for q in common if base[m][q] and not rag[m][q])
    rows.append((m, len(common), b, g, mcnemar_exact(brk, fix)))

ps.apply()

# ---------- figure 1: dumbbell ----------
fig, ax = plt.subplots(figsize=(6.6, 3.4))
y = np.arange(len(rows))[::-1]
for yy, (m, n, b, g, p) in zip(y, rows):
    ba, ga = 100 * b / n, 100 * g / n
    ax.plot([ba, ga], [yy, yy], color=ps.LIGHT, lw=2.2, zorder=1, solid_capstyle="round")
    ax.scatter(ba, yy, s=42, color=ps.BLUE, zorder=3, label="no retrieval" if yy == y[0] else None)
    ax.scatter(ga, yy, s=42, color=ps.RED, zorder=3, label="retrieval" if yy == y[0] else None)
    star = "*" if p < 0.05 else ""
    ax.text(max(ba, ga) + 0.35, yy, f"{ga - ba:+.1f}{star}", va="center", fontsize=7.5, color=ps.INK)

ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlabel("accuracy (%)")
ax.set_xlim(78, 99)
ax.set_title("Retrieval lowers accuracy for six of eight models")
ax.legend(loc="lower right", ncol=1)
ps.save(fig, OUT, "rag_delta_by_model")

# ---------- figure 2: distribution ----------
def counts(d):
    per = defaultdict(int)
    for m, dq in d.items():
        for q, ok in dq.items():
            per[q] += int(ok)
    return per


cb, cr = counts(base), counts(rag)
ks = list(range(9))
bvals = [sum(1 for v in cb.values() if v == k) for k in ks]
rvals = [sum(1 for v in cr.values() if v == k) for k in ks]

fig, ax = plt.subplots(figsize=(6.6, 3.0))
x = np.arange(len(ks))
w = 0.38
ax.bar(x - w / 2, bvals, w, color=ps.BLUE, label="no retrieval")
ax.bar(x + w / 2, rvals, w, color=ps.RED, label="retrieval")
ax.set_xticks(x)
ax.set_xticklabels([str(k) for k in ks])
ax.set_xlabel("number of the eight models answering correctly")
ax.set_ylabel("questions")
ax.set_title("Retrieval shifts questions out of unanimous agreement")
ax.legend()
for xi, (b, r) in enumerate(zip(bvals, rvals)):
    if b > 60 or r > 60:
        ax.text(xi - w / 2, b + 12, str(b), ha="center", fontsize=7, color=ps.INK)
        ax.text(xi + w / 2, r + 12, str(r), ha="center", fontsize=7, color=ps.INK)
ps.save(fig, OUT, "rag_item_distribution")

print("baseline per-item counts:", dict(zip(ks, bvals)))
print("rag per-item counts:     ", dict(zip(ks, rvals)))
print("wrote outputs/figures/rag_delta_by_model.{png,pdf} and rag_item_distribution.{png,pdf}")
