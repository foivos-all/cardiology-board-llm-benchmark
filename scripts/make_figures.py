"""Paper figures.

Builds every figure from the analysis tables, so it costs nothing and can be
re-run whenever the tables change (for example after another model or run is
added). Run the analysis scripts first:

  python scripts/export_csv.py
  python scripts/analyze_accuracy.py --tag run1
  python scripts/analyze_cost.py --tag run1
  python scripts/analyze_reproducibility.py
  python scripts/analyze_rag.py
  python scripts/make_figures.py

Writes figures/paper/<name>.png (300 dpi) and .pdf:
  fig1_accuracy_cost      accuracy vs cost per correct answer (log), 95% CI
  fig2_module_heatmap     accuracy by module, CATHSAP and ACCSAP
  fig3_bank_comparison    ACCSAP vs CATHSAP accuracy per model
  fig4_figure_vs_text     figure vs text-only question accuracy per model
  fig5_accuracy           overall accuracy with 95% CI and the leading group
  fig6_cost               cost per 1,000 questions (log)
  fig7_response_time      median and 90th-percentile response time
  fig8_reproducibility    run 1 vs run 2: accuracy and answer flips
  fig9_rag                retrieval: accuracy change and extra cost
  fig10_rag_relevance     retrieval: changed answers by passage relevance
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import plotstyle as ps  # noqa: E402
import study  # noqa: E402

A = study.TABLES
OUT = study.FIGURES / "paper"
WIDTH = 7.0  # inches, full page width


def short(n):
    return n.replace("Claude ", "")


def dollars(x, _=None):
    if x >= 1:
        return f"${x:,.0f}"
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return f"${s}"


def vendor_legend(ax, vendors, y=1.02, ncol=None):
    handles = [Line2D([], [], marker="o", ls="", ms=5, color=study.VENDOR_COLORS[v],
                      label=study.VENDOR_NAMES[v]) for v in study.VENDOR_ORDER if v in vendors]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(handles),
              handletextpad=0.1, columnspacing=0.9)


def hgrid(ax):
    ax.grid(axis="y")
    ax.tick_params(axis="x", length=0)


def vgrid(ax):
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)


# ---------------------------------------------------------------- 1 scatter

def fig_accuracy_cost(acc, cost):
    d = cost.merge(acc[["model", "ci_low", "ci_high"]], on="model", suffixes=("", "_a"))
    d["acc"] = d["accuracy"] * 100
    fig, ax = plt.subplots(figsize=(WIDTH, 4.6))
    for _, r in d.iterrows():
        c = study.color(r["model"])
        ax.errorbar(r["cost_per_correct"], r["acc"], yerr=[[r["acc"] - r["ci_low"] * 100], [r["ci_high"] * 100 - r["acc"]]],
                    fmt="o", ms=5.5, color=c, ecolor=c, elinewidth=1.1, capthick=1.1, zorder=3)
    # The expensive, accurate models crowd the top right: their labels go in a
    # column to the right of the cluster, joined by leader lines.
    cluster = (d["acc"] >= 94.5) & (d["cost_per_correct"] >= 0.006)
    col_x = d.loc[cluster, "cost_per_correct"].max() * 2.2 if cluster.any() else None
    cy = 98.8
    for _, r in d[cluster].sort_values("acc", ascending=False).iterrows():
        ax.annotate(r["name"], (r["cost_per_correct"], r["acc"]), xytext=(col_x, cy), textcoords="data",
                    fontsize=6.6, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=ps.FAINT, shrinkA=0, shrinkB=3))
        cy -= 0.8
    rest = d[~cluster]
    lx = np.log10(rest["cost_per_correct"].values)
    ly = study.spread(lx, rest["acc"].values, gap=0.72, xwin=0.5)
    for (_, r), y, x in zip(rest.iterrows(), ly, lx):
        ax.annotate(r["name"], (r["cost_per_correct"], r["acc"]), xytext=(10 ** (x + 0.045), y), textcoords="data",
                    fontsize=6.6, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=ps.FAINT, shrinkA=0, shrinkB=3)
                    if abs(y - r["acc"]) > 0.25 else None)
    ax.set_xscale("log")
    lo = 10 ** np.floor(np.log10(d["cost_per_correct"].min()))
    hi = 10 ** np.ceil(np.log10(d["cost_per_correct"].max()) + 0.15)
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(dollars))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ymin = np.floor(d["ci_low"].min() * 100 / 5) * 5
    ax.set_ylim(ymin, 100)
    ax.set_yticks(np.arange(ymin, 100.1, 5))
    ax.set_xlabel("Cost per correct answer (USD, log scale)")
    ax.set_ylabel("Accuracy (%)")
    hgrid(ax)
    vendor_legend(ax, set(d["vendor"]), y=1.0, ncol=5)
    ax.set_title("Accuracy and cost", pad=34)
    ps.save(fig, OUT, "fig1_accuracy_cost")


# ---------------------------------------------------------------- 2 heatmap

def fig_module_heatmap(sub, order, n_total):
    m = sub[sub["dimension"] == "module"].copy()
    m["bank"] = m["level"].str.split(" ").str[0]
    m["num"] = m["level"].str.split(" ").str[1].astype(int)
    m["label"] = m["level"].str.split(" ", n=2).str[2]
    cmap, norm = ps.heat_cmap()
    banks = [("CATHSAP", "Interventional cardiology"), ("ACCSAP", "General cardiology")]
    # Layout in inches: left label column, then one square-ish cell per model.
    left, right, cell_w, cell_h, head, gap, foot = 2.35, 0.1, 0.198, 0.215, 1.45, 0.25, 0.75
    nrows = {b: m[m["bank"] == b]["num"].nunique() for b, _ in banks}
    W = left + cell_w * len(order) + right
    H = sum(head + nrows[b] * cell_h for b, _ in banks) + gap + foot
    fig = plt.figure(figsize=(W, H))
    top = H
    for i, (bank, title) in enumerate(banks):
        b = m[m["bank"] == bank]
        piv = b.pivot_table(index="num", columns="model", values="accuracy")[order] * 100
        ns = b.groupby("num")["n"].first().astype(int)
        labels = b.groupby("num")["label"].first()
        h = nrows[bank] * cell_h
        y0 = top - head - h
        ax = fig.add_axes([left / W, y0 / H, cell_w * len(order) / W, h / H])
        ax.pcolormesh(piv.values, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.2)
        for (r, c), v in np.ndenumerate(piv.values):
            if not np.isnan(v):
                ax.text(c + 0.5, r + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=5.6,
                        color="white" if v >= 80 else ps.INK)
        ax.set_ylim(len(piv), 0)
        ax.set_yticks(np.arange(len(piv)) + 0.5, [f"{labels[k]} (n={ns[k]})" for k in piv.index], fontsize=6.8)
        ax.set_xticks(np.arange(len(order)) + 0.5, [short(study.name(s)) for s in order], rotation=90, fontsize=6.5)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.text(0.02 / W, (top - 0.05) / H, "AB"[i], fontsize=12, weight="bold", va="top")
        fig.text(0.3 / W, (top - 0.08) / H, title, fontsize=10, weight="bold", va="top")
        fig.text(0.3 / W, (top - 0.29) / H, f"{bank} · {int(ns.sum())} questions", fontsize=7.5, va="top")
        top = y0 - gap
    cax = fig.add_axes([(W - right - 2.0) / W, 0.22 / H, 2.0 / W, 0.1 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal",
                      ticks=[50, 75, 100])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7)
    fig.text((W - right - 2.1) / W, 0.27 / H, "Accuracy (%)", fontsize=7.5, ha="right", va="center")
    fig.text(0.3 / W, 0.27 / H, "Models ordered by overall accuracy (left = highest).\n"
             "Values below 50% share the lightest colour.", fontsize=6.3, color=ps.MUTED, va="center")
    ps.save(fig, OUT, "fig2_module_heatmap")


# ---------------------------------------------------------------- dumbbells

def dumbbell(df, a, b, la, lb, ca, cb, title, subtitle, name, xlabel="Accuracy (%)"):
    d = df.sort_values(a).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.78, 0.22 * len(d) + 1.3))
    y = np.arange(len(d))
    for i, r in d.iterrows():
        ax.plot([r[a], r[b]], [i, i], color=ps.GRID, lw=2.2, zorder=1, solid_capstyle="round")
    ax.scatter(d[a], y, s=26, color=ca, zorder=3, label=la)
    ax.scatter(d[b], y, s=26, color=cb, zorder=3, label=lb)
    for i, r in d.iterrows():
        gap = r[b] - r[a]
        ax.text(max(r[a], r[b]) + 0.6, i, f"{gap:+.1f}", va="center", fontsize=6.3, color=ps.MUTED)
    ax.set_yticks(y, d["name"])
    ax.set_xlabel(xlabel)
    vgrid(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_xlim(min(d[a].min(), d[b].min()) - 2, max(d[a].max(), d[b].max()) + 3.5)
    ax.set_title(title, pad=24)
    ax.text(0, -0.9 / (0.22 * len(d) + 1.3), subtitle, transform=ax.transAxes, fontsize=6.3, color=ps.MUTED,
            va="top")
    ps.save(fig, OUT, name)


def fig_bank(sub, acc):
    b = sub[sub["dimension"] == "bank"].pivot_table(index=["model", "name"], columns="level", values="accuracy")
    b = (b * 100).reset_index()
    dumbbell(b, "CATHSAP", "ACCSAP", "CATHSAP (interventional)", "ACCSAP (general)", ps.ORANGE, ps.PURPLE,
             "Accuracy by question bank", "Number: ACCSAP minus CATHSAP, percentage points.", "fig3_bank_comparison")


def fig_fig_text(sub):
    q = sub[sub["dimension"] == "question type"].pivot_table(index=["model", "name"], columns="level",
                                                             values="accuracy")
    q = (q * 100).reset_index()
    dumbbell(q, "figure", "text", "Questions with a figure (n=208)", "Text-only questions (n=825)", ps.RED, ps.BLUE,
             "Figure versus text-only questions", "Number: text minus figure, percentage points.",
             "fig4_figure_vs_text")


# ---------------------------------------------------------------- 5 accuracy

def fig_accuracy(acc, tiers):
    d = acc.sort_values("accuracy").reset_index(drop=True)
    lead = set(tiers.loc[tiers["leading_group"].astype(bool), "model"])
    fig, ax = plt.subplots(figsize=(WIDTH * 0.75, 0.22 * len(d) + 1.2))
    y = np.arange(len(d))
    top = d["accuracy"].max() * 100
    for i, r in d.iterrows():
        c = study.color(r["model"])
        ax.errorbar(r["accuracy"] * 100, i, xerr=[[(r["accuracy"] - r["ci_low"]) * 100],
                                                 [(r["ci_high"] - r["accuracy"]) * 100]],
                    fmt="o", ms=4.8, color=c, ecolor=c, elinewidth=1.1, capthick=1.1)
        ax.text(r["ci_high"] * 100 + 0.4, i, f"{r['accuracy'] * 100:.1f}", va="center", fontsize=6.4)
    labels = [n + ("  *" if m in lead else "") for n, m in zip(d["name"], d["model"])]
    ax.set_yticks(y, labels)
    ax.set_xlabel("Accuracy (%), 95% CI")
    vgrid(ax)
    xmin = np.floor(d["ci_low"].min() * 100 / 5) * 5
    ax.set_xlim(xmin, 100)
    ax.set_xticks(np.arange(xmin, 100.1, 5))
    vendor_legend(ax, set(d["vendor"]), y=1.0, ncol=5)
    ax.set_title("Overall accuracy, 1,033 questions", pad=30)
    ax.text(0, -0.09, f"* Leading group: not significantly below the top model ({top:.1f}%); exact McNemar, "
            "Holm-corrected.", transform=ax.transAxes, fontsize=6.3, color=ps.MUTED, va="top")
    ps.save(fig, OUT, "fig5_accuracy")


# ---------------------------------------------------------------- 6 cost, 7 time

def fig_cost(cost):
    d = cost.sort_values("cost_per_1000").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.75, 0.22 * len(d) + 1.2))
    y = np.arange(len(d))
    ax.barh(y, d["cost_per_1000"], color=[study.color(m) for m in d["model"]], height=0.62)
    for i, r in d.iterrows():
        ax.text(r["cost_per_1000"] * 1.08, i, dollars(round(r["cost_per_1000"], 2)), va="center", fontsize=6.4)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(dollars))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(d["cost_per_1000"].min() / 2, d["cost_per_1000"].max() * 3)
    ax.set_yticks(y, d["name"])
    ax.set_xlabel("Cost per 1,000 questions (USD, log scale)")
    vgrid(ax)
    vendor_legend(ax, set(d["vendor"]), y=1.0, ncol=5)
    ax.set_title("Cost of answering", pad=30)
    ps.save(fig, OUT, "fig6_cost")


def fig_time(cost):
    d = cost.sort_values("wall_s_median").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.75, 0.22 * len(d) + 1.2))
    y = np.arange(len(d))
    for i, r in d.iterrows():
        c = study.color(r["model"])
        ax.plot([r["wall_s_median"], r["wall_s_p90"]], [i, i], color=c, alpha=0.45, lw=2)
        ax.scatter(r["wall_s_median"], i, s=24, color=c, zorder=3)
        ax.scatter(r["wall_s_p90"], i, s=24, facecolor="white", edgecolor=c, zorder=3, lw=1.1)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y, d["name"])
    ax.set_xlabel("Seconds per question (log scale)")
    vgrid(ax)
    h = [Line2D([], [], marker="o", ls="", color=ps.INK, ms=5, label="Median"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=ps.INK, ms=5, label="90th percentile")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("Response time", pad=24)
    ps.save(fig, OUT, "fig7_response_time")


# ---------------------------------------------------------------- 8 reproducibility

def fig_repro(rep):
    d = rep.copy()
    d["vendor"] = d["model"].map(study.vendor)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 0.2 * len(d) + 1.9), gridspec_kw={"width_ratios": [1, 1.15],
                                                                                          "wspace": 0.55})
    lo = np.floor(min(d["accuracy_a"].min(), d["accuracy_b"].min()) * 100) - 1
    a1.plot([lo, 100], [lo, 100], color=ps.FAINT, lw=0.8, ls="--", zorder=1)
    for _, r in d.iterrows():
        a1.scatter(r["accuracy_a"] * 100, r["accuracy_b"] * 100, s=24, color=study.color(r["model"]), zorder=3)
    a1.set_xlim(lo, 99)
    a1.set_ylim(lo, 99)
    lab = d[(d["accuracy_b"] - d["accuracy_a"]).abs() * 100 >= 0.9]
    ly = study.spread(lab["accuracy_a"].values * 100, lab["accuracy_b"].values * 100, gap=0.45, xwin=3)
    for (_, r), y in zip(lab.iterrows(), ly):
        a1.annotate(r["name"], (r["accuracy_a"] * 100, r["accuracy_b"] * 100),
                    xytext=(r["accuracy_a"] * 100 + 0.5, y), textcoords="data", fontsize=6.2, va="center")
    a1.set_xlabel("Run 1 accuracy (%)")
    a1.set_ylabel("Run 2 accuracy (%)")
    a1.grid(True)
    a1.spines["left"].set_visible(False)
    a1.set_title("Accuracy in two identical runs", pad=8)
    ps.panel_letter(a1, "A", x=-0.22, y=1.02)
    vendor_legend(a1, set(d["vendor"]), y=-0.32, ncol=3)
    a1.get_legend().set_bbox_to_anchor((0.5, -0.12))
    a1.get_legend()._loc = 9  # upper center, below the axis
    e = d.sort_values("flip_rate").reset_index(drop=True)
    y = np.arange(len(e))
    a2.barh(y - 0.2, e["flip_rate_text"] * 100, height=0.38, color=ps.BLUE, label="Text-only")
    a2.barh(y + 0.2, e["flip_rate_figure"] * 100, height=0.38, color=ps.RED, label="With a figure")
    a2.set_yticks(y, e["name"], fontsize=6.6)
    a2.set_xlabel("Answers changing right/wrong (%)")
    vgrid(a2)
    a2.legend(loc="lower right")
    a2.set_title("Answers that flipped between runs", pad=8)
    ps.panel_letter(a2, "B", x=-0.42, y=1.02)
    ps.save(fig, OUT, "fig8_reproducibility")


# ---------------------------------------------------------------- 9, 10 RAG

def fig_rag(rag):
    d = rag.sort_values("change_points").reset_index(drop=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 0.2 * len(d) + 1.9), gridspec_kw={"wspace": 0.62})
    y = np.arange(len(d))
    band = d["noise_change_points"].abs().max() if "noise_change_points" in d else None
    if band and not np.isnan(band):
        a1.axvspan(-band, band, color=ps.LIGHT, lw=0, zorder=0)
    a1.axvline(0, color=ps.FAINT, lw=0.8)
    for i, r in d.iterrows():
        c = study.color(r["model"])
        a1.errorbar(r["change_points"], i, xerr=[[r["change_points"] - r["change_ci_low"]],
                                                 [r["change_ci_high"] - r["change_points"]]],
                    fmt="o", ms=4.5, color=c, ecolor=c, elinewidth=1.0, capthick=1.0)
    a1.set_yticks(y, d["name"], fontsize=6.6)
    a1.set_xlabel("Accuracy change with retrieval (points), 95% CI")
    vgrid(a1)
    a1.set_title("Effect on accuracy", pad=8)
    ps.panel_letter(a1, "A", x=-0.5, y=1.02)
    for _, r in d.iterrows():
        a2.scatter(r["cost_ratio"], r["change_points"], s=24, color=study.color(r["model"]), zorder=3)
    a2.axhline(0, color=ps.FAINT, lw=0.8)
    a2.set_xlabel("Cost with retrieval ÷ cost without")
    a2.set_ylabel("Accuracy change (points)")
    a2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×"))
    a2.grid(True)
    a2.spines["left"].set_visible(False)
    a2.set_title("Extra cost for the change", pad=8)
    ps.panel_letter(a2, "B", x=-0.2, y=1.02)
    lx = d["cost_ratio"].values
    ly = study.spread(lx, d["change_points"].values, gap=0.085, xwin=1.0)
    for (_, r), y in zip(d.iterrows(), ly):
        a2.annotate(r["name"], (r["cost_ratio"], r["change_points"]), xytext=(r["cost_ratio"] + 0.06, y),
                    textcoords="data", fontsize=5.6, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.35, color=ps.FAINT, shrinkA=0, shrinkB=2)
                    if abs(y - r["change_points"]) > 0.03 else None)
    a2.set_xlim(right=d["cost_ratio"].max() + 0.9)
    vendor_legend(a2, set(d["model"].map(study.vendor)), y=1.0, ncol=5)
    leg = a2.get_legend()
    leg.remove()
    fig.legend(handles=leg.legend_handles, labels=[t.get_text() for t in leg.get_texts()], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=10, handletextpad=0.1, columnspacing=0.9)
    fig.text(0.0, -0.06, "A: shaded band = the largest change any model showed between two identical runs "
             "without retrieval.", fontsize=6.3, color=ps.MUTED)
    ps.save(fig, OUT, "fig9_rag")


def fig_rag_relevance(rel, base):
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 3.0))
    x = np.arange(len(rel))
    w = 0.36
    ax.bar(x - w / 2, rel["hurt_rate_if_right"] * 100, w, color=ps.RED, label="Hurt: right → wrong")
    ax.bar(x + w / 2, rel["helped_rate_if_wrong"] * 100, w, color=ps.GREEN, label="Helped: wrong → right")
    for i, r in rel.iterrows():
        ax.text(i - w / 2, r["hurt_rate_if_right"] * 100 + 0.6, f"{r['hurt_rate_if_right'] * 100:.1f}",
                ha="center", fontsize=6.4)
        ax.text(i + w / 2, r["helped_rate_if_wrong"] * 100 + 0.6, f"{r['helped_rate_if_wrong'] * 100:.1f}",
                ha="center", fontsize=6.4)
    if base is not None:
        ax.axhline(base[0] * 100, color=ps.RED, ls="--", lw=0.8)
        ax.axhline(base[1] * 100, color=ps.GREEN, ls="--", lw=0.8)
    ax.set_xticks(x, [f"{t} on topic\n({q} questions)" for t, q in zip(rel["topic_match"], rel["questions"])])
    ax.set_ylabel("% of answers")
    hgrid(ax)
    ax.set_ylim(0, rel["helped_rate_if_wrong"].max() * 100 * 1.3)
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("Changed answers by passage relevance", pad=8)
    ax.text(0, -0.25, "Retrieved passages from a topic that fits the question's module. Dashed: the same rates "
            "between two identical runs without retrieval.", transform=ax.transAxes, fontsize=6.1, color=ps.MUTED,
            va="top", wrap=True)
    ps.save(fig, OUT, "fig10_rag_relevance")


def noise_base():
    try:
        d = pd.read_csv(study.RESULTS, usecols=["tag", "model", "id", "correct", "status"], low_memory=False)
    except (FileNotFoundError, ValueError):
        return None
    d = d[(d["status"] == "answered") & d["tag"].isin(["run1", "run2"])]
    w = d.pivot_table(index=["model", "id"], columns="tag", values="correct", aggfunc="last").dropna()
    a, b = w["run1"].astype(bool), w["run2"].astype(bool)
    return (a & ~b).sum() / a.sum(), (~a & b).sum() / (~a).sum()


def main():
    ps.apply()
    acc = pd.read_csv(A / "run1" / "accuracy.csv")
    cost = pd.read_csv(A / "run1" / "cost.csv")
    sub = pd.read_csv(A / "run1" / "accuracy_subgroups.csv")
    tiers = pd.read_csv(A / "run1" / "tiers.csv")
    order = acc.sort_values("accuracy", ascending=False)["model"].tolist()

    fig_accuracy_cost(acc, cost)
    fig_module_heatmap(sub, order, int(acc["n"].iloc[0]))
    fig_bank(sub, acc)
    fig_fig_text(sub)
    fig_accuracy(acc, tiers)
    fig_cost(cost)
    fig_time(cost)
    rep = A / "reproducibility" / "per_model.csv"
    if rep.exists():
        fig_repro(pd.read_csv(rep))
    rag = A / "rag" / "per_model.csv"
    if rag.exists():
        fig_rag(pd.read_csv(rag))
        fig_rag_relevance(pd.read_csv(A / "rag" / "by_relevance.csv"), noise_base())
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
