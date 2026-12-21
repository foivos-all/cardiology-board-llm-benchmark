"""Is a stronger model worth its cost? Cost, cost per correct answer, the
cost-accuracy frontier, the extra cost of each extra correct answer, response
time and token use per model.

Costs are what OpenRouter actually billed for each call (including reasoning
tokens and any truncated replies), not list prices. Reads
outputs/results_all.csv (run scripts/export_csv.py first). No API calls.

Writes to analysis/<tag>/:
  cost.csv        per model: accuracy, cost per 1,000 questions, cost per correct
                  answer, frontier membership, tokens, response times
  frontier.csv    steps along the cost-accuracy frontier: extra $ per extra
                  correct answer, and whether the accuracy step is significant
  value.csv       every model in the leading group (not significantly below the
                  best) against the cheapest model in that group
and figures/<tag>/:
  cost_vs_accuracy, cost_per_correct, response_time, tokens (png + pdf)

  python scripts/analyze_cost.py            run1
  python scripts/analyze_cost.py --tag run2
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import plotstyle  # noqa: E402
import study  # noqa: E402
from study import name  # noqa: E402

PER = 1000  # costs are reported per 1,000 questions


def per_model(df):
    rows = []
    for m, g in df.groupby("model"):
        n, k = len(g), int(g["correct"].sum())
        lo, hi = study.wilson(k, n)
        cost = g["cost"].sum()
        ttft = g["or_latency_ms"].dropna() / 1000
        rows.append({
            "model": m, "name": name(m), "vendor": study.vendor(m), "n": n, "correct": k,
            "accuracy": k / n, "ci_low": lo, "ci_high": hi,
            "cost_total": cost,
            "cost_per_1000": cost / n * PER,
            "cost_per_correct": cost / k if k else np.nan,
            "correct_per_dollar": k / cost if cost else np.nan,
            "truncated_cost_share": g.loc[g["truncated"], "cost"].sum() / cost if cost else 0.0,
            "prompt_tokens_mean": g["prompt_tokens"].mean(),
            "completion_tokens_mean": g["completion_tokens"].mean(),
            "reasoning_tokens_mean": g["reasoning_tokens"].fillna(0).mean(),
            "reasoning_share": g["reasoning_tokens"].fillna(0).sum() / g["completion_tokens"].sum(),
            "wall_s_median": g["wall_s"].median(),
            "wall_s_p90": g["wall_s"].quantile(0.9),
            "first_token_s_median": ttft.median() if len(ttft) else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("cost_per_1000").reset_index(drop=True)
    # On the frontier: no cheaper model is at least as accurate.
    best_so_far, front = -1.0, []
    for _, r in out.iterrows():
        front.append(r["accuracy"] > best_so_far)
        best_so_far = max(best_so_far, r["accuracy"])
    out["frontier"] = front
    return out


def frontier_steps(df, cost):
    """Each step up the frontier: what it costs per extra correct answer, and
    whether the gain in accuracy is statistically real (paired exact McNemar)."""
    w = study.wide(df).astype(bool)
    f = cost[cost["frontier"]].reset_index(drop=True)
    rows = []
    for i in range(1, len(f)):
        a, b = f.iloc[i - 1], f.iloc[i]
        b_only, a_only, p = study.mcnemar(w[b["model"]], w[a["model"]])
        d_acc = b["accuracy"] - a["accuracy"]
        d_cost = b["cost_per_1000"] - a["cost_per_1000"]
        rows.append({
            "from": a["name"], "to": b["name"],
            "accuracy_from": a["accuracy"], "accuracy_to": b["accuracy"], "accuracy_gain_points": d_acc * 100,
            "cost_per_1000_from": a["cost_per_1000"], "cost_per_1000_to": b["cost_per_1000"],
            "cost_ratio": b["cost_per_1000"] / a["cost_per_1000"],
            "extra_correct_per_1000": d_acc * PER,
            "extra_cost_per_extra_correct": d_cost / (d_acc * PER) if d_acc > 0 else np.nan,
            "to_right_from_wrong": b_only, "from_right_to_wrong": a_only, "p_mcnemar": p,
        })
    return pd.DataFrame(rows)


def value_table(df, cost, tiers_path):
    """Models not significantly below the best (from analyze_accuracy.py),
    compared with the cheapest of them."""
    if not tiers_path.exists():
        print(f"note: {tiers_path} not found; run analyze_accuracy.py first for the value table")
        return pd.DataFrame()
    tiers = pd.read_csv(tiers_path)
    lead = set(tiers.loc[tiers["leading_group"], "model"])
    g = cost[cost["model"].isin(lead)].sort_values("cost_per_1000")
    base = g.iloc[0]
    w = study.wide(df).astype(bool)
    rows = []
    for _, r in g.iterrows():
        m_only, b_only, p = study.mcnemar(w[r["model"]], w[base["model"]])
        rows.append({"model": r["model"], "name": r["name"], "accuracy": r["accuracy"],
                     "cost_per_1000": r["cost_per_1000"], "baseline": base["name"],
                     "accuracy_vs_baseline_points": (r["accuracy"] - base["accuracy"]) * 100,
                     "cost_multiple_of_baseline": r["cost_per_1000"] / base["cost_per_1000"],
                     "p_mcnemar_vs_baseline": p if r["model"] != base["model"] else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures

def dollars(x, _=None):
    return f"${x:,.0f}" if x >= 10 else (f"${x:.1f}" if x >= 1 else f"${x:.2f}")


def fig_cost_vs_accuracy(cost, n_q, outdir, tag):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    f = cost[cost["frontier"]]
    ax.plot(f["cost_per_1000"], f["accuracy"] * 100, color=plotstyle.FAINT, lw=1.4, zorder=1, ls="--")
    for _, r in cost.iterrows():
        c = study.color(r["model"])
        ax.plot([r["cost_per_1000"]] * 2, [r["ci_low"] * 100, r["ci_high"] * 100], color=c, alpha=0.3, lw=1.2, zorder=1)
        ax.scatter(r["cost_per_1000"], r["accuracy"] * 100, s=34 if r["frontier"] else 22, color=c, zorder=3,
                   edgecolor=plotstyle.INK if r["frontier"] else "white", linewidth=0.9)
    # labels: nudge apart vertically where neighbours would overlap
    lab = study.spread(list(np.log10(cost["cost_per_1000"])), list(cost["accuracy"] * 100), gap=0.55, xwin=0.45)
    pos = dict(zip(cost["model"], lab))
    for _, r in cost.iterrows():
        x, y0, y1 = r["cost_per_1000"], r["accuracy"] * 100, pos[r["model"]]
        ax.annotate(r["name"], (x, y0), xytext=(x * 1.12, y1 - 0.15), textcoords="data",
                    fontsize=6.6, color=plotstyle.INK if r["frontier"] else plotstyle.MUTED,
                    arrowprops={"arrowstyle": "-", "color": plotstyle.FAINT, "lw": 0.5} if abs(y1 - y0) > 0.3 else None)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_xlabel(f"Cost per 1,000 questions (log scale, actual billed cost)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, which="major")
    plotstyle.title_block(ax, "Accuracy against cost",
                          f"{n_q} questions, {tag}. Outlined points and dashed line: the cost-accuracy frontier\n"
                          "(no cheaper model is as accurate). Vertical lines: 95% CI on accuracy.")
    plotstyle.save(fig, outdir, "cost_vs_accuracy")


def fig_cost_per_correct(cost, outdir):
    c = cost.sort_values("cost_per_correct", ascending=False)
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(c) + 1.4))
    y = np.arange(len(c))
    ax.barh(y, c["cost_per_correct"] * 100, color=[study.color(m) for m in c["model"]], height=0.62)
    for i, v in enumerate(c["cost_per_correct"] * 100):
        ax.text(v * 1.08, i, f"{v:.2f}¢", va="center", fontsize=7.4, color=plotstyle.MUTED)
    ax.set_yticks(y, c["name"])
    ax.set_xscale("log")
    ax.set_xlabel("Cost per correct answer (US cents, log scale)")
    ax.grid(axis="x")
    plotstyle.title_block(ax, "Cost per correct answer",
                          "Total billed cost divided by the number of correct answers.")
    plotstyle.save(fig, outdir, "cost_per_correct")


def fig_response_time(df, cost, outdir):
    order = cost.sort_values("wall_s_median")["model"]
    data = [df.loc[df["model"] == m, "wall_s"].dropna().values for m in order]
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(order) + 1.4))
    bp = ax.boxplot(data, orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
                    medianprops={"color": plotstyle.INK, "lw": 1.2}, whiskerprops={"color": plotstyle.FAINT},
                    capprops={"color": plotstyle.FAINT})
    for patch, m in zip(bp["boxes"], order):
        patch.set(facecolor=study.color(m), alpha=0.55, edgecolor="none")
    ax.set_yticks(range(1, len(order) + 1), [name(m) for m in order])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel("Seconds per question, request to full reply (log scale)")
    ax.grid(axis="x")
    plotstyle.title_block(ax, "Response time",
                          "Box: middle half of questions; line: median; whiskers: 1.5x IQR, outliers hidden.\n"
                          "Measured from our side, 8 parallel calls per model; includes network and queueing.")
    plotstyle.save(fig, outdir, "response_time")


def fig_tokens(cost, outdir):
    c = cost.sort_values("completion_tokens_mean")
    vis = c["completion_tokens_mean"] - c["reasoning_tokens_mean"]
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(c) + 1.4))
    y = np.arange(len(c))
    ax.barh(y, c["reasoning_tokens_mean"], color=plotstyle.BLUE, height=0.62, label="Reasoning (hidden)")
    ax.barh(y, vis, left=c["reasoning_tokens_mean"], color=plotstyle.LIGHT, height=0.62, label="Visible reply")
    ax.set_yticks(y, c["name"])
    ax.set_xlabel("Output tokens per question (mean)")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    plotstyle.title_block(ax, "Output tokens per question",
                          "All models were sent the same 'medium' reasoning setting. Both parts are billed as output.")
    plotstyle.save(fig, outdir, "tokens")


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

    cost = per_model(df)
    steps = frontier_steps(df, cost)
    value = value_table(df, cost, tdir / "tiers.csv")
    cost.to_csv(tdir / "cost.csv", index=False)
    steps.to_csv(tdir / "frontier.csv", index=False)
    value.to_csv(tdir / "value.csv", index=False)

    fig_cost_vs_accuracy(cost, n_q, fdir, args.tag)
    fig_cost_per_correct(cost, fdir)
    fig_response_time(df, cost, fdir)
    fig_tokens(cost, fdir)

    print(f"\n{args.tag}: {n_q} questions x {df['model'].nunique()} models; total billed ${cost['cost_total'].sum():.2f}\n")
    print(f"{'model':20s} {'acc':>6s} {'$/1000q':>8s} {'¢/correct':>9s} {'front':>5s} {'reason':>7s} {'med s':>6s} {'p90 s':>6s}")
    for _, r in cost.sort_values("accuracy", ascending=False).iterrows():
        print(f"{r['name']:20s} {r['accuracy']:6.1%} {r['cost_per_1000']:8.2f} {r['cost_per_correct'] * 100:9.3f} "
              f"{'yes' if r['frontier'] else '':>5s} {r['reasoning_tokens_mean']:7.0f} {r['wall_s_median']:6.1f} {r['wall_s_p90']:6.1f}")
    print("\nsteps up the cost-accuracy frontier:")
    for _, s in steps.iterrows():
        print(f"  {s['from']} -> {s['to']}: +{s['accuracy_gain_points']:.1f} points for {s['cost_ratio']:.1f}x the cost "
              f"(${s['extra_cost_per_extra_correct']:.3f} per extra correct answer; McNemar p={s['p_mcnemar']:.3g})")
    if len(value):
        print(f"\nleading group (not significantly below the best) vs its cheapest member, {value.iloc[0]['name']}:")
        for _, v in value.iterrows():
            print(f"  {v['name']:20s} {v['accuracy']:6.1%}  {v['accuracy_vs_baseline_points']:+5.1f} points  "
                  f"{v['cost_multiple_of_baseline']:5.1f}x the cost")
    print(f"tables -> {tdir}\nfigures -> {fdir}")


if __name__ == "__main__":
    main()
