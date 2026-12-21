"""How much do results change when the same run is repeated?

Compares two runs with identical settings (default run1 vs run2), question by
question for each model. Reads outputs/results_all.csv (run
scripts/export_csv.py first). No API calls.

Writes to analysis/reproducibility/:
  per_model.csv     per model: accuracy in each run, change, exact McNemar p,
                    answers that flipped right->wrong and wrong->right, letter
                    changes, Cohen's kappa (correctness and letter), and the
                    change in cost and response time
  per_question.csv  per question: how many models changed their answer
  ranks.csv         each model's rank in each run, and Spearman correlation
and figures/reproducibility/:
  run_vs_run, flips (png + pdf)

  python scripts/analyze_reproducibility.py
  python scripts/analyze_reproducibility.py --a run1 --b run2
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import plotstyle  # noqa: E402
import study  # noqa: E402
from study import name  # noqa: E402


def kappa(x, y):
    """Cohen's kappa for two equal-length label sequences."""
    x, y = np.asarray(x), np.asarray(y)
    po = (x == y).mean()
    labels = np.union1d(x, y)
    pe = sum((x == lab).mean() * (y == lab).mean() for lab in labels)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def paired(a, b):
    """Rows answered in both runs, joined on (model, question)."""
    keep = ["model", "id", "has_figure", "correct", "pred", "cost", "wall_s", "unanswered"]
    m = a[keep].merge(b[keep], on=["model", "id", "has_figure"], suffixes=("_a", "_b"))
    lost = len(a) + len(b) - 2 * len(m)
    if lost:
        print(f"note: {lost} (model, question) records are in only one run and are left out")
    return m


def per_model(m):
    rows = []
    for mod, g in m.groupby("model"):
        a, b = g["correct_a"].values, g["correct_b"].values
        b_only, a_only, p = study.mcnemar(b, a)
        rows.append({
            "model": mod, "name": name(mod), "n": len(g),
            "accuracy_a": a.mean(), "accuracy_b": b.mean(), "change_points": (b.mean() - a.mean()) * 100,
            "mean_accuracy": (a.mean() + b.mean()) / 2,
            "right_to_wrong": a_only, "wrong_to_right": b_only,
            "flip_rate": (a != b).mean(),
            "letter_change_rate": (g["pred_a"] != g["pred_b"]).mean(),
            "kappa_correct": kappa(a, b),
            "kappa_letter": kappa(g["pred_a"], g["pred_b"]),
            "p_mcnemar": p,
            "cost_a": g["cost_a"].sum(), "cost_b": g["cost_b"].sum(),
            "cost_change_pct": (g["cost_b"].sum() / g["cost_a"].sum() - 1) * 100 if g["cost_a"].sum() else np.nan,
            "wall_s_median_a": g["wall_s_a"].median(), "wall_s_median_b": g["wall_s_b"].median(),
            "flip_rate_text": (g.loc[~g["has_figure"], "correct_a"] != g.loc[~g["has_figure"], "correct_b"]).mean(),
            "flip_rate_figure": (g.loc[g["has_figure"], "correct_a"] != g.loc[g["has_figure"], "correct_b"]).mean(),
        })
    out = pd.DataFrame(rows).sort_values("flip_rate").reset_index(drop=True)
    out["p_holm"] = study.holm(out["p_mcnemar"])
    return out


def per_question(m):
    g = m.assign(letter_changed=m["pred_a"] != m["pred_b"], flipped=m["correct_a"] != m["correct_b"])
    q = g.groupby(["id", "has_figure"]).agg(
        models=("model", "size"), letter_changed=("letter_changed", "sum"), flipped=("flipped", "sum"),
        correct_a=("correct_a", "sum"), correct_b=("correct_b", "sum")).reset_index()
    return q.sort_values(["flipped", "letter_changed"], ascending=False)


def ranks(pm):
    r = pm[["model", "name", "accuracy_a", "accuracy_b"]].copy()
    r["rank_a"] = r["accuracy_a"].rank(ascending=False, method="min").astype(int)
    r["rank_b"] = r["accuracy_b"].rank(ascending=False, method="min").astype(int)
    r["rank_change"] = r["rank_b"] - r["rank_a"]
    rho, p = spearmanr(r["accuracy_a"], r["accuracy_b"])
    return r.sort_values("rank_a"), rho, p


# ------------------------------------------------------------------ figures

def fig_run_vs_run(pm, la, lb, outdir):
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    lo = np.floor(min(pm["accuracy_a"].min(), pm["accuracy_b"].min()) * 100) - 1
    ax.plot([lo, 100], [lo, 100], color=plotstyle.FAINT, lw=1, ls="--", zorder=1)
    span = 100 - lo
    lab = study.spread(list(pm["accuracy_a"] * 100), list(pm["accuracy_b"] * 100), gap=span * 0.022, xwin=span * 0.2)
    for (_, r), y1 in zip(pm.iterrows(), lab):
        x, y0 = r["accuracy_a"] * 100, r["accuracy_b"] * 100
        ax.scatter(x, y0, s=26, color=study.color(r["model"]), zorder=3)
        ax.annotate(r["name"], (x, y0), xytext=(x + span * 0.012, y1 - span * 0.004), textcoords="data",
                    fontsize=6.4, color=plotstyle.MUTED,
                    arrowprops={"arrowstyle": "-", "color": plotstyle.FAINT, "lw": 0.5} if abs(y1 - y0) > span * 0.01 else None)
    ax.set_xlim(lo, 100)
    ax.set_ylim(lo, 100)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Accuracy in {la} (%)")
    ax.set_ylabel(f"Accuracy in {lb} (%)")
    ax.grid(True)
    plotstyle.title_block(ax, "Same run, repeated", "Each point is one model. On the dashed line = identical score.")
    plotstyle.save(fig, outdir, "run_vs_run")


def fig_flips(pm, la, lb, outdir):
    p = pm.sort_values("flip_rate")
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(p) + 1.4))
    y = np.arange(len(p))
    rw = p["right_to_wrong"] / p["n"] * 100
    wr = p["wrong_to_right"] / p["n"] * 100
    ax.barh(y, rw, color=plotstyle.RED, height=0.62, label=f"Right in {la}, wrong in {lb}")
    ax.barh(y, wr, left=rw, color=plotstyle.GREEN, height=0.62, label=f"Wrong in {la}, right in {lb}")
    for i, (a, b) in enumerate(zip(rw, wr)):
        ax.text(a + b + 0.15, i, f"{a + b:.1f}%", va="center", fontsize=7.4, color=plotstyle.MUTED)
    ax.set_yticks(y, p["name"])
    ax.set_xlabel("Questions whose answer flipped between runs (%)")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    plotstyle.title_block(ax, "Answers that changed between identical runs",
                          "Same questions, prompt, settings and host; only the day differs.")
    plotstyle.save(fig, outdir, "flips")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", default="run1")
    ap.add_argument("--b", default="run2")
    ap.add_argument("--results", default=str(study.RESULTS))
    ap.add_argument("--out-name", default="reproducibility")
    args = ap.parse_args()

    plotstyle.apply()
    a = study.load(args.a, args.results)
    b = study.load(args.b, args.results)
    tdir = study.TABLES / args.out_name
    fdir = study.FIGURES / args.out_name
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    m = paired(a, b)
    pm = per_model(m)
    pq = per_question(m)
    rk, rho, rho_p = ranks(pm)
    pm.to_csv(tdir / "per_model.csv", index=False)
    pq.to_csv(tdir / "per_question.csv", index=False)
    rk.to_csv(tdir / "ranks.csv", index=False)
    fig_run_vs_run(pm, args.a, args.b, fdir)
    fig_flips(pm, args.a, args.b, fdir)

    print(f"\n{args.a} vs {args.b}: {m['id'].nunique()} questions x {m['model'].nunique()} models\n")
    print(f"{'model':20s} {args.a:>6s} {args.b:>6s} {'change':>7s} {'flips':>6s} {'r->w':>5s} {'w->r':>5s} "
          f"{'kappa':>6s} {'p_holm':>7s} {'cost':>6s}")
    for _, r in pm.iterrows():
        print(f"{r['name']:20s} {r['accuracy_a']:6.1%} {r['accuracy_b']:6.1%} {r['change_points']:+6.1f} "
              f"{r['flip_rate']:6.1%} {r['right_to_wrong']:5d} {r['wrong_to_right']:5d} {r['kappa_correct']:6.2f} "
              f"{r['p_holm']:7.3f} {r['cost_change_pct']:+5.0f}%")
    moved = rk[rk["rank_change"] != 0]
    print(f"\nrank order: Spearman rho = {rho:.3f}; {len(moved)} of {len(rk)} models changed rank "
          f"(largest move {moved['rank_change'].abs().max() if len(moved) else 0})")
    print(f"questions where at least one model flipped: {(pq['flipped'] > 0).sum()} of {len(pq)}; "
          f"where at least a quarter of models flipped: {(pq['flipped'] >= pq['models'] / 4).sum()}")
    print(f"tables -> {tdir}\nfigures -> {fdir}")


if __name__ == "__main__":
    main()
