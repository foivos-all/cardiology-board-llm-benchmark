"""Figures for the CRT manuscript: accuracy and cost by question bank.

Reads only stored result files. Writes:

  outputs/figures/accuracy_by_bank.png
  outputs/figures/accuracy_by_module.png
  outputs/figures/cost_vs_accuracy_models.png

The figures carry no title: titles and explanations live in the manuscript
captions. Colours are from the Okabe-Ito colour-blind-safe palette, and each
colour keeps one meaning across the three figures (banks in the first two,
providers in the third).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plotstyle  # noqa: E402

OUT = ROOT / "outputs" / "figures"
EXCLUDED = {"accsap-m11-q030"}

# Okabe-Ito
ACCSAP = "#0072B2"
CATHSAP = "#D55E00"
ANTHROPIC = "#CC79A7"
OPENAI = "#009E73"
GOOGLE = "#E69F00"
JEV = "#4D4D4D"

PROVIDER = {
    "claude": ("Anthropic", ANTHROPIC),
    "gpt": ("OpenAI", OPENAI),
    "gemini": ("Google", GOOGLE),
    "jev": ("Decision model", JEV),
}

DISPLAY = {
    "gpt-6.1-sol": "GPT-6.1-sol",
    "claude-opus-5.5": "Claude Opus 5.5",
    "gemini-3.8-flash": "Gemini 3.8-flash",
    "gpt-6.1-terra": "GPT-6.1-terra",
    "claude-sonnet-5.5": "Claude Sonnet 5.5",
    "gpt-6-luna": "GPT-6-luna",
    "claude-haiku-5.5": "Claude Haiku 5.5",
    "gemini-3.5-flash-lite": "Gemini 3.5-flash-lite",
    "jev-1.14": "Jev 1.14",
}

MODULE_LABEL = {
    "1. Case Selection & Managment": "Case Selection",
    "2. Procedural Techniques I": "Procedural Techniques I",
    "3. Procedural Techniques II": "Procedural Techniques II",
    "4. Complications": "Complications",
    "5. Catheter-Based Management": "Catheter-Based (Noncoron.)",
    "6. Basic science": "Basic Science",
    "7. Anatomy": "Anatomy & Variants",
    "8. Pharmacology": "Pharmacology",
    "9. Cardiac Imaging & Assessment": "Imaging & Assessment",
    "10. Miscellaneous Topics": "Misc. Topics",
    "1. Arrhythmias": "Arrhythmias",
    "2. Coronary Artery Disease": "Coronary Disease",
    "3. Heart Failure & Cardiomyo...": "Heart Failure",
    "4. Valvular disease": "Valvular Disease",
    "5. Pericaridal Disease": "Pericardial Disease",
    "6. Congenital Heart Disease": "Congenital HD",
    "7. Vascular Diseases": "Vascular Diseases",
    "8. Systemic Hypertension and Hy": "Hypertension & Hypotension",
    "9. Pulmonary Circulation Disord": "Pulmonary Circulation",
    "10. Systemic Disorders Affectin": "Systemic Disorders",
    "11. Miscellaneous Topics in Car": "Misc. CV Medicine",
}


def label(model):
    return DISPLAY.get(model, model)


def provider(model):
    return PROVIDER[model.split("-")[0]]


def fig_by_bank(models):
    models = models.sort_values("accuracy", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ys = np.arange(len(models))
    off = 0.17
    for y, (_, r) in zip(ys, models.iterrows()):
        for bank, color, dy in (("accsap", ACCSAP, off), ("cathsap", CATHSAP, -off)):
            lo, hi = 100 * r[f"{bank}_ci95_lo"], 100 * r[f"{bank}_ci95_hi"]
            ax.plot([lo, hi], [y + dy, y + dy], color=color, lw=1.7, alpha=0.45, solid_capstyle="round", zorder=2)
            ax.scatter([100 * r[f"{bank}_accuracy"]], [y + dy], s=34, color=color, edgecolor="white", linewidth=0.7, zorder=3)
        gap = 100 * (r["accsap_accuracy"] - r["cathsap_accuracy"])
        ax.text(1.012, y, f"{gap:.1f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.2, color=plotstyle.MUTED, clip_on=False)
    ax.set_yticks(ys, [label(m) for m in models["model"]])
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlim(68, 100.5)
    ax.set_xlabel("Accuracy on the 827 questions, with 95% Wilson interval")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="x", color=plotstyle.GRID, lw=0.9)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.text(1.012, len(models) - 0.2, "gap (pp)", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=7.8, color=plotstyle.MUTED, clip_on=False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=ACCSAP, ms=6, label="ACCSAP (general, n = 438)"),
        plt.Line2D([], [], marker="o", ls="", color=CATHSAP, ms=6, label="CATHSAP (interventional, n = 389)"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, borderaxespad=0, columnspacing=1.6)
    plotstyle.save(fig, OUT, "accuracy_by_bank")


def module_accuracy():
    g = pd.read_csv(ROOT / "outputs" / "mcq_graded_regraded.csv")
    g = g[~g["id"].isin(EXCLUDED)].copy()
    g["model"] = g["responder"].str.rsplit("/", n=1).str[-1]
    g["correct"] = g["correct"].astype(int)
    g = g[g["model"] != "jev-1.14"]
    return g


def fig_by_module(g):
    modules = (
        g.groupby(["bank", "module"])["correct"]
        .mean()
        .reset_index()
        .sort_values(["bank", "correct"])
    )
    counts = g.groupby(["bank", "module"])["id"].nunique().to_dict()
    cats = modules[modules["bank"] == "cathsap"].sort_values("correct", ascending=False)
    accs = modules[modules["bank"] == "accsap"].sort_values("correct", ascending=False)
    models = sorted(g["model"].unique())
    jitter = [(-1 + 2 * k / (len(models) - 1)) * 0.19 for k in range(len(models))]

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(7.6, 7.0),
        gridspec_kw={"height_ratios": [len(cats), len(accs)], "hspace": 0.12},
    )

    def panel(ax, frame, caption, color):
        n = len(frame)
        ys = list(range(n))[::-1]  # best module at the top
        for y, (_, r) in zip(ys, frame.iterrows()):
            qs = g[(g["bank"] == r["bank"]) & (g["module"] == r["module"])]
            vals = [qs[qs["model"] == m]["correct"].mean() for m in models]
            ax.plot([min(vals), max(vals)], [y, y], color=plotstyle.LIGHT, lw=3.6, solid_capstyle="round", zorder=1)
            for k, v in enumerate(vals):
                ax.scatter([v], [y + jitter[k]], s=13, color=color, alpha=0.55, linewidth=0, zorder=2)
            mean = float(np.mean(vals))
            ax.plot([mean, mean], [y - 0.31, y + 0.31], color=plotstyle.INK, lw=1.4, zorder=3)
            ax.text(1.012, y, f"{mean:.1%}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.6, color=plotstyle.INK, clip_on=False)
        labels = [
            f"{MODULE_LABEL.get(r['module'], r['module'].split('. ', 1)[-1])}  ({counts[(r['bank'], r['module'])]})"
            for _, r in frame.iterrows()
        ]
        ax.set_yticks(ys, labels)
        ax.set_ylim(-0.75, n + 0.45)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=plotstyle.GRID, lw=0.9)
        ax.grid(axis="y", visible=False)
        ax.spines["bottom"].set_color(plotstyle.LIGHT)
        ax.text(0.004, 0.995, caption, transform=ax.transAxes, ha="left", va="top", fontsize=8.4, fontweight="bold", color=color)

    n_cat = g[g["bank"] == "cathsap"]["id"].nunique()
    n_acc = g[g["bank"] == "accsap"]["id"].nunique()
    panel(ax_top, cats, f"CATHSAP, interventional ({n_cat} questions)", CATHSAP)
    panel(ax_bot, accs, f"ACCSAP, general ({n_acc} questions)", ACCSAP)

    ax_bot.set_xlim(0.45, 1.006)
    ax_bot.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax_bot.set_xlabel("Accuracy on the module's questions (number of questions in brackets)")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.spines["bottom"].set_visible(False)

    handles = [
        plt.Line2D([], [], marker="o", ls="", color=plotstyle.GRAY, ms=4.5, label="single LLM"),
        plt.Line2D([], [], marker="|", ls="", color=plotstyle.INK, ms=10, mew=1.4, label="mean of the eight LLMs"),
    ]
    ax_bot.legend(handles=handles, loc="lower left", borderaxespad=0.7)
    plotstyle.save(fig, OUT, "accuracy_by_module")


def fig_cost(models, costs):
    costs = costs.copy()
    costs["model"] = costs["strategy"].str.replace("single:", "", regex=False)
    costs = costs[(costs["strategy"].str.startswith("single:")) | (costs["strategy"] == "jev-1.14")].copy()
    ci = models.set_index("model")[["ci95_lo", "ci95_hi"]]

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for _, r in costs.iterrows():
        name, color = provider(r["model"])
        x = r["usd_per_correct"]
        lo, hi = ci.loc[r["model"]]
        ax.plot([x, x], [lo, hi], color=color, lw=1.4, alpha=0.45, solid_capstyle="round", zorder=2)
        ax.scatter(
            [x],
            [r["accuracy"]],
            s=62 if r["model"] == "jev-1.14" else 52,
            marker="D" if r["model"] == "jev-1.14" else "o",
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )

    offsets = {
        "gpt-6-luna": (9, 5),
        "claude-haiku-5.5": (9, -3),
        "jev-1.14": (9, 0),
        "gemini-3.5-flash-lite": (9, 0),
        "gpt-6.1-terra": (9, -13),
        "gemini-3.8-flash": (-9, 3),
        "gpt-6.1-sol": (9, 6),
        "claude-opus-5.5": (9, 4),
        "claude-sonnet-5.5": (-9, -11),
    }
    for _, r in costs.iterrows():
        dx, dy = offsets.get(r["model"], (9, 4))
        ax.annotate(
            label(r["model"]),
            (r["usd_per_correct"], r["accuracy"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            va="bottom" if dy > 0 else ("center" if dy == 0 else "top"),
            fontsize=7.9,
            color=plotstyle.INK,
        )

    ax.set_xscale("log")
    ax.set_xlim(2e-5, 3.5e-3)
    ax.set_ylim(0.74, 0.985)
    ax.set_yticks(np.arange(0.76, 0.97, 0.04))
    ax.set_xlabel("Cost per correct answer (USD, log scale)")
    ax.set_ylabel("Accuracy (95% Wilson interval)")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "$" + f"{v:.5f}".rstrip("0").rstrip(".")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="both", color=plotstyle.GRID, lw=0.9)
    ax.tick_params(axis="y", length=0)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=ANTHROPIC, ms=6, label="Anthropic"),
        plt.Line2D([], [], marker="o", ls="", color=OPENAI, ms=6, label="OpenAI"),
        plt.Line2D([], [], marker="o", ls="", color=GOOGLE, ms=6, label="Google"),
        plt.Line2D([], [], marker="D", ls="", color=JEV, ms=5.5, label="Jev 1.14 (decision model)"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=4, borderaxespad=0, columnspacing=1.4, handletextpad=0.3)
    plotstyle.save(fig, OUT, "cost_vs_accuracy_models")


def main():
    plotstyle.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    models = pd.read_csv(ROOT / "outputs" / "domain_by_model.csv")
    costs = pd.read_csv(ROOT / "outputs" / "cost_per_correct.csv")
    fig_by_bank(models)
    fig_by_module(module_accuracy())
    fig_cost(models, costs)
    print("wrote accuracy_by_bank, accuracy_by_module and cost_vs_accuracy_models")


if __name__ == "__main__":
    main()
