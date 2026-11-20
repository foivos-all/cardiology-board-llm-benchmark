"""Cost per correct answer against accuracy, one point per strategy.

Reads outputs/cost_points.csv, written by scripts/cost_analysis.py. No API calls.

  cost_vs_accuracy   accuracy against USD per correct answer, log scale

Every strategy is identified by colour in the legend rather than by a label next
to its point: the five pooled strategies sit inside 1.5 percentage points of
each other, so inline labels collide at any readable size.
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import plotstyle as ps  # noqa: E402

OUT = Path("outputs/figures")

pts = []
for r in csv.DictReader(open("outputs/cost_points.csv", newline="", encoding="utf-8")):
    pts.append(
        {
            "label": r["label"],
            "family": r["family"],
            "acc": float(r["accuracy"]),
            "cost": float(r["usd_per_correct"]),
        }
    )

POOLED_ORDER = [
    "majority vote (8)",
    "judge only (8 drafts, 1 judge)",
    "routed: majority, council on disputes",
    "council (8 drafts, 8 reviews, 1 judge)",
    "council + retrieval",
]
POOLED_COLOR = {
    "majority vote (8)": ps.ORANGE,
    "judge only (8 drafts, 1 judge)": ps.PURPLE,
    "council (8 drafts, 8 reviews, 1 judge)": ps.GREEN,
    "routed: majority, council on disputes": ps.BLUE,
    "council + retrieval": ps.RED,
}
POOLED_LABEL = {
    "majority vote (8)": "majority vote (8 drafts)",
    "judge only (8 drafts, 1 judge)": "judge only, no review",
    "council (8 drafts, 8 reviews, 1 judge)": "council (8 drafts, 8 reviews, 1 judge)",
    "routed: majority, council on disputes": "routed: council on disputes only",
    "council + retrieval": "council + retrieval",
}

ps.apply()
fig, ax = plt.subplots(figsize=(7.2, 4.4))

for p in pts:
    if p["family"] == "single":
        ax.scatter(p["cost"], 100 * p["acc"], s=30, color=ps.GRAY, alpha=0.9, zorder=3)
    elif p["family"] == "single_rag":
        ax.scatter(
            p["cost"], 100 * p["acc"], s=30, facecolor="white", edgecolor=ps.FAINT, lw=1.0, zorder=2
        )
    elif p["family"] == "jev":
        ax.scatter(p["cost"], 100 * p["acc"], s=58, marker="X", color=ps.RED, zorder=4)
    else:
        ax.scatter(
            p["cost"],
            100 * p["acc"],
            s=70,
            color=POOLED_COLOR[p["label"]],
            zorder=5,
            edgecolor="white",
            linewidth=0.8,
        )

# only the two isolated points get a label
for p in pts:
    if p["label"] == "gpt-6-luna":
        ax.annotate(
            "gpt-6-luna", (p["cost"], 100 * p["acc"]), textcoords="offset points",
            xytext=(9, -3), fontsize=7.5, color=ps.INK,
        )

best_single = max((p for p in pts if p["family"] == "single"), key=lambda p: p["acc"])
ax.axhline(100 * best_single["acc"], color=ps.FAINT, ls=(0, (4, 4)), lw=0.9, zorder=1)
ax.text(
    0.995,
    100 * best_single["acc"] + 0.35,
    "best single model",
    transform=ax.get_yaxis_transform(),
    ha="right",
    va="bottom",
    fontsize=7.2,
    color=ps.MUTED,
)

handles = [
    Line2D([], [], marker="o", ls="", color=ps.GRAY, ms=5, label="single model"),
    Line2D([], [], marker="o", ls="", mfc="white", mec=ps.FAINT, ms=5, label="single model + retrieval"),
    Line2D([], [], marker="X", ls="", color=ps.RED, ms=6.5, label="Jev 1.14 (decision model)"),
]
handles += [
    Line2D([], [], marker="o", ls="", color=POOLED_COLOR[k], ms=6.5, label=POOLED_LABEL[k])
    for k in POOLED_ORDER
]
ax.legend(
    handles=handles,
    loc="lower right",
    ncol=1,
    fontsize=7.6,
    handletextpad=0.6,
    borderaxespad=0.8,
    labelspacing=0.5,
)

ax.set_xscale("log")
ax.set_xlim(1e-5, 2e-1)
ax.set_ylim(76, 100.5)
ax.set_xlabel("Cost per correct answer (USD, log scale)")
ax.set_ylabel("Accuracy")
ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
ps.title_block(
    ax,
    "Accuracy plateaus where cost keeps rising",
    "Each point is a strategy. The eight single models span 85–96% at costs that\n"
    "differ 60-fold; the council adds 0.6 points for 36× the best model's cost.",
)
ps.save(fig, OUT, "cost_vs_accuracy")

print("wrote outputs/figures/cost_vs_accuracy.{png,pdf}")
for p in sorted(pts, key=lambda d: -d["acc"]):
    print(f"  {p['label']:42s} {100 * p['acc']:5.1f}%  ${p['cost']:.6f}")
