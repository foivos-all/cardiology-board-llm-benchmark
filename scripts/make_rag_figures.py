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
from matplotlib.lines import Line2D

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
fig, ax = plt.subplots(figsize=(7.2, 3.6))
y = list(range(len(rows)))[::-1]
for yy, (m, n, b, g, p) in zip(y, rows):
    ba, ga = 100 * b / n, 100 * g / n
    ax.plot([ba, ga], [yy, yy], color=ps.LIGHT, lw=3.2, zorder=1, solid_capstyle="round")
    ax.scatter(ba, yy, s=46, color=ps.BLUE, zorder=3, edgecolor="white", linewidth=0.8)
    ax.scatter(ga, yy, s=46, color=ps.RED, zorder=3, edgecolor="white", linewidth=0.8)
    star = "*" if p < 0.05 else ""
    delta = f"{ga - ba:+.1f}".replace("-", "\u2212")
    ax.text(99.2, yy, f"{delta}{star}", va="center", ha="left", fontsize=7.6, color=ps.INK)

ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Accuracy on the same questions")
ax.set_xlim(78, 101.6)
ax.set_xticks([80, 85, 90, 95])
ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
ax.text(99.2, len(rows) - 0.15, "change", ha="left", va="bottom", fontsize=7.4, color=ps.MUTED)
handles = [
    Line2D([], [], marker="o", ls="", color=ps.BLUE, ms=6, label="no retrieval"),
    Line2D([], [], marker="o", ls="", color=ps.RED, ms=6, label="retrieval"),
]
ax.legend(handles=handles, loc="upper left", ncol=1, borderaxespad=0.7)
ax.grid(axis="x", color=ps.GRID, lw=0.9)
ax.grid(axis="y", visible=False)
ax.spines["bottom"].set_color(ps.LIGHT)
ps.title_block(
    ax,
    "Retrieval lowers accuracy for six of eight models",
    "Paired on the same questions; the label is the change in percentage points.\n"
    "Asterisks mark p < 0.05 by the exact McNemar test.",
)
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

fig, ax = plt.subplots(figsize=(7.0, 3.4))
ys = ks[::-1]
for yy, b, r in zip(ys, bvals, rvals):
    d = r - b
    colour = ps.RED if d < 0 else ps.BLUE
    ax.barh([yy], [d], color=colour, height=0.62, zorder=3)
    txt = f"{d:+d}  ({b} \u2192 {r})".replace("-", "\u2212")
    if abs(d) >= 30:
        ax.text(d / 2, yy, txt, va="center", ha="center", fontsize=8.0, color="white", fontweight="bold")
    else:
        left = d < 0
        ax.text(
            d - 1.6 if left else d + 1.6,
            yy,
            txt,
            va="center",
            ha="right" if left else "left",
            fontsize=7.6,
            color=ps.INK,
        )

ax.axvline(0, color=ps.MUTED, lw=1.0, zorder=4)
ax.set_yticks(ys, [f"{k} of 8" for k in ks])
ax.set_ylim(-0.6, 8.6)
ax.set_xlim(-96, 78)
ax.set_xlabel("Change in the number of questions at each level of agreement")
ax.grid(axis="x", color=ps.GRID, lw=0.9)
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", length=0)
ax.spines["bottom"].set_visible(False)
ps.title_block(
    ax,
    "Retrieval breaks up unanimous agreement",
    f"Each bar is retrieval minus no retrieval. It costs {abs(rvals[8] - bvals[8])} questions\n"
    f"that all eight models had right and adds {rvals[7] - bvals[7]} at seven of eight.",
)
ps.save(fig, OUT, "rag_item_distribution")

print("baseline per-item counts:", dict(zip(ks, bvals)))
print("rag per-item counts:     ", dict(zip(ks, rvals)))
print("wrote outputs/figures/rag_delta_by_model.{png,pdf} and rag_item_distribution.{png,pdf}")
