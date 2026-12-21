"""How well each model answers: accuracy, subgroups, unanswered rates, and
which differences between models are real.

Reads outputs/results_all.csv (run scripts/export_csv.py first). No API calls.

Writes to analysis/<tag>/:
  accuracy.csv           per model: accuracy with 95% CI, unanswered and truncated rates
  accuracy_subgroups.csv per model x subgroup (text/figure, bank, module)
  figure_gap.csv         per model: figure minus text accuracy, paired-free CI
  pairwise.csv           every pair of models: exact McNemar, Holm-adjusted
  tiers.csv              per model: is it distinguishable from the best model?
and figures/<tag>/:
  accuracy.png/pdf, figure_vs_text.png/pdf, module_heatmap.png/pdf

  python scripts/analyze_accuracy.py            run1
  python scripts/analyze_accuracy.py --tag run2
"""

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import plotstyle  # noqa: E402
import study  # noqa: E402
from study import name, wilson  # noqa: E402


def acc_row(g):
    n, k = len(g), int(g["correct"].sum())
    lo, hi = wilson(k, n)
    return pd.Series({"n": n, "correct": k, "accuracy": k / n if n else np.nan, "ci_low": lo, "ci_high": hi})


def per_model(df):
    rows = []
    for m, g in df.groupby("model"):
        r = acc_row(g).astype(object)
        r["model"] = m
        r["name"] = name(m)
        r["vendor"] = study.vendor(m)
        r["unanswered"] = int(g["unanswered"].sum())
        r["unanswered_rate"] = g["unanswered"].mean()
        r["truncated"] = int(g["truncated"].sum())
        r["truncated_rate"] = g["truncated"].mean()
        # accuracy among the questions the model did answer (for the caveat on truncation)
        ans = g[~g["unanswered"]]
        r["accuracy_when_answered"] = ans["correct"].mean() if len(ans) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    return out


def subgroups(df):
    df = df.assign(
        figure=np.where(df["has_figure"], "figure", "text"),
        module_label=[study.module_label(b, m) for b, m in zip(df["bank"], df["module"])],
    )
    rows = []
    for dim, col in (("question type", "figure"), ("bank", "bank"), ("module", "module_label")):
        for (m, level), g in df.groupby(["model", col]):
            rows.append({"model": m, "name": name(m), "dimension": dim,
                         "level": str(level).upper() if dim == "bank" else level, **acc_row(g).to_dict()})
    return pd.DataFrame(rows)[["model", "name", "dimension", "level", "n", "correct", "accuracy", "ci_low", "ci_high"]]


def figure_gap(df):
    """Figure minus text accuracy per model. The two groups are different
    questions, so the CI uses the unpaired normal approximation."""
    rows = []
    for m, g in df.groupby("model"):
        f, t = g[g["has_figure"]]["correct"], g[~g["has_figure"]]["correct"]
        d = f.mean() - t.mean()
        se = np.sqrt(f.mean() * (1 - f.mean()) / len(f) + t.mean() * (1 - t.mean()) / len(t))
        rows.append({"model": m, "name": name(m), "text_accuracy": t.mean(), "figure_accuracy": f.mean(),
                     "n_text": len(t), "n_figure": len(f), "gap": d,
                     "gap_ci_low": d - 1.96 * se, "gap_ci_high": d + 1.96 * se})
    return pd.DataFrame(rows).sort_values("gap")


def pairwise(df, acc):
    w = study.wide(df).astype(bool)
    order = list(acc["model"])
    rows = []
    for a, b in itertools.combinations(order, 2):
        a_only, b_only, p = study.mcnemar(w[a], w[b])
        rows.append({"model_a": a, "model_b": b, "name_a": name(a), "name_b": name(b),
                     "acc_a": w[a].mean(), "acc_b": w[b].mean(), "diff": w[a].mean() - w[b].mean(),
                     "a_right_b_wrong": a_only, "b_right_a_wrong": b_only, "p": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = study.holm(out["p"])
    out["significant"] = out["p_holm"] < 0.05
    return out


def tiers(acc, pw):
    """For each model: is it significantly below the top model? Models not
    distinguishable from the top form the leading group."""
    best = acc.iloc[0]["model"]
    rows = []
    for _, r in acc.iterrows():
        if r["model"] == best:
            rows.append({"model": best, "name": name(best), "vs_best_diff": 0.0, "p_holm": np.nan, "leading_group": True})
            continue
        hit = pw[((pw.model_a == best) & (pw.model_b == r["model"])) | ((pw.model_b == best) & (pw.model_a == r["model"]))].iloc[0]
        rows.append({"model": r["model"], "name": r["name"], "vs_best_diff": r["accuracy"] - acc.iloc[0]["accuracy"],
                     "p_holm": hit["p_holm"], "leading_group": not hit["significant"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures

def fig_accuracy(acc, tier, n_q, outdir, tag):
    lead = set(tier.loc[tier["leading_group"], "model"])
    a = acc.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(a) + 1.4))
    y = np.arange(len(a))
    for i, (_, r) in enumerate(a.iterrows()):
        c = study.color(r["model"])
        ax.plot([r["ci_low"] * 100, r["ci_high"] * 100], [i, i], color=c, lw=1.6, alpha=0.55, solid_capstyle="round")
        ax.scatter(r["accuracy"] * 100, i, s=26, color=c, zorder=3,
                   edgecolor=plotstyle.INK if r["model"] in lead else c, linewidth=1.1 if r["model"] in lead else 0)
        ax.text(r["ci_high"] * 100 + 0.4, i, f"{r['accuracy'] * 100:.1f}", va="center", fontsize=7.6, color=plotstyle.MUTED)
    ax.set_yticks(y, [r["name"] + ("  *" if r["model"] in lead else "") for _, r in a.iterrows()])
    ax.set_xlabel("Accuracy (%), 95% CI")
    ax.grid(axis="x")
    lo = max(0, np.floor(a["ci_low"].min() * 100 / 5) * 5 - 2)
    ax.set_xlim(lo, 100)
    plotstyle.title_block(ax, "Accuracy by model",
                          f"{n_q} board questions, one run ({tag}). * not significantly below the top model\n"
                          "(exact McNemar, Holm-corrected). Colour = vendor; grey = Chinese open-weight labs.")
    plotstyle.save(fig, outdir, "accuracy")


def fig_figure_vs_text(gap, outdir):
    g = gap.sort_values("text_accuracy")
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(g) + 1.4))
    for i, (_, r) in enumerate(g.iterrows()):
        ax.plot([r["text_accuracy"] * 100, r["figure_accuracy"] * 100], [i, i], color=plotstyle.LIGHT, lw=2.2, zorder=1)
        ax.scatter(r["text_accuracy"] * 100, i, s=22, color=plotstyle.GRAY, zorder=2, label="Text only" if i == 0 else None)
        ax.scatter(r["figure_accuracy"] * 100, i, s=22, color=plotstyle.BLUE, zorder=3, label="With figure" if i == 0 else None)
    ax.set_yticks(range(len(g)), g["name"])
    ax.set_xlabel("Accuracy (%)")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    n_t, n_f = int(g["n_text"].iloc[0]), int(g["n_figure"].iloc[0])
    plotstyle.title_block(ax, "Questions with a figure vs text only",
                          f"{n_t} text-only and {n_f} figure questions. Different questions in each group, so the gap\n"
                          "mixes figure reading with topic and difficulty differences.")
    plotstyle.save(fig, outdir, "figure_vs_text")


def fig_module_heatmap(sub, acc, outdir):
    m = sub[sub["dimension"] == "module"]
    mat = m.pivot(index="level", columns="model", values="accuracy")
    ns = m.groupby("level")["n"].first().astype(int)
    order_models = list(acc["model"])
    mat = mat[order_models]
    # banks grouped, modules in their book order
    def key(lbl):
        bank, num = lbl.split(" ")[:2]
        return (bank, int(num))
    mat = mat.loc[sorted(mat.index, key=key)]
    fig, ax = plt.subplots(figsize=(0.36 * len(order_models) + 3.6, 0.3 * len(mat) + 2.2))
    im = ax.imshow(mat.values * 100, aspect="auto", cmap="Blues", vmin=max(40, np.nanmin(mat.values) * 100 - 5), vmax=100)
    ax.set_xticks(range(len(order_models)), [name(x) for x in order_models], rotation=60, ha="right", fontsize=7.4)
    ax.set_yticks(range(len(mat)), [f"{lbl}  (n={ns[lbl]})" for lbl in mat.index], fontsize=7.4)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j] * 100
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.8,
                    color="white" if v > 85 else plotstyle.INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=7)
    plotstyle.title_block(ax, "Accuracy by module",
                          "Models ordered by overall accuracy, best on the left. Small modules have wide uncertainty.")
    plotstyle.save(fig, outdir, "module_heatmap")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--results", default=str(study.RESULTS))
    args = ap.parse_args()

    plotstyle.apply()
    df = study.load(args.tag, args.results)
    tdir = study.TABLES / args.tag
    fdir = study.FIGURES / args.tag
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    n_q = df["id"].nunique()

    acc = per_model(df)
    sub = subgroups(df)
    gap = figure_gap(df)
    pw = pairwise(df, acc)
    tier = tiers(acc, pw)

    acc.to_csv(tdir / "accuracy.csv", index=False)
    sub.to_csv(tdir / "accuracy_subgroups.csv", index=False)
    gap.to_csv(tdir / "figure_gap.csv", index=False)
    pw.to_csv(tdir / "pairwise.csv", index=False)
    tier.to_csv(tdir / "tiers.csv", index=False)

    fig_accuracy(acc, tier, n_q, fdir, args.tag)
    fig_figure_vs_text(gap, fdir)
    fig_module_heatmap(sub, acc, fdir)

    print(f"\n{args.tag}: {n_q} questions x {df['model'].nunique()} models\n")
    lead = set(tier.loc[tier["leading_group"], "model"])
    print(f"{'#':>2} {'model':20s} {'acc':>6s} {'95% CI':>13s} {'unans':>6s} {'trunc':>6s} {'fig-text':>9s}")
    g = gap.set_index("model")
    for _, r in acc.iterrows():
        print(f"{r['rank']:2d} {r['name'] + (' *' if r['model'] in lead else ''):20s} {r['accuracy']:6.1%} "
              f"{r['ci_low']:6.1%}-{r['ci_high']:5.1%} {r['unanswered_rate']:6.1%} {r['truncated_rate']:6.1%} "
              f"{g.loc[r['model'], 'gap'] * 100:+8.1f}")
    print("\n* not significantly below the top model (exact McNemar, Holm-corrected over "
          f"{len(pw)} pairs; {int(pw['significant'].sum())} pairs differ significantly)")
    print(f"tables -> {tdir}\nfigures -> {fdir}")


if __name__ == "__main__":
    main()
