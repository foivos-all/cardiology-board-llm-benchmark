"""Is retrieval (RAG) worth it? Accuracy change, extra cost, and why answers changed.

Compares the RAG run (default tag "rag") with the same models' run without
retrieval (default "run1"), question by question. Where run2 exists, the
run1-vs-run2 difference is used as the yardstick for ordinary run-to-run noise:
an RAG effect no bigger than that is not an effect.

Passage quality is judged without any model call, from what was retrieved
(outputs/rag/contexts.jsonl):
  topic match  how many of the 5 passages come from corpus topics that fit the
               question's module (a rough heuristic; two "miscellaneous" modules
               have no expected topic and are left out of it)
  hub share    how many of the 5 passages are "hubs": passages retrieved for an
               unusually large number of different questions, usually because
               they match generic clinical wording rather than the content
  top score    the best dense similarity among the 5

Reads outputs/results_all.csv (run scripts/export_csv.py first) and
outputs/<rag tag>/contexts.jsonl. No API calls.

Writes to analysis/rag/:
  per_model.csv     accuracy without and with RAG, change with 95% CI, exact
                    McNemar (Holm), answers helped and hurt, the same flips
                    between run1 and run2 for comparison, extra cost, extra
                    input tokens, cost per extra correct answer
  per_question.csv  passage-quality measures and how many models RAG helped or
                    hurt on each question
  by_relevance.csv  helped and hurt rates by passage topic match, all models
  hubs.csv          the most-retrieved passages
and figures/rag/:
  rag_effect, rag_cost, rag_relevance (png + pdf)

  python scripts/analyze_rag.py
  python scripts/analyze_rag.py --rag rag --base run1 --noise run2
"""

import argparse
import json
import sys
from collections import Counter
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

PER = 1000

# Corpus topics (folders under corpus/open) expected to help each module.
# A heuristic for passage relevance, not a gold standard.
EXPECTED = {
    ("accsap", 1): {"arrhythmia", "atrial_fibrillation", "ventricular_arrhythmia"},
    ("accsap", 2): {"acs", "stemi", "chronic_coronary", "pci", "pci_complications", "cto", "bifurcation"},
    ("accsap", 3): {"heart_failure", "cardiomyopathy", "cardiogenic_shock", "systemic"},
    ("accsap", 4): {"valvular", "aortic_stenosis", "mitral"},
    ("accsap", 5): {"pericardial"},
    ("accsap", 6): {"congenital"},
    ("accsap", 7): {"vascular"},
    ("accsap", 8): {"hypertension"},
    ("accsap", 9): {"pulmonary_hypertension"},
    ("accsap", 10): {"systemic"},
    ("cathsap", 1): {"acs", "stemi", "chronic_coronary", "pci", "valvular", "aortic_stenosis", "cardiogenic_shock"},
    ("cathsap", 2): {"pci", "bifurcation", "cto", "anatomy"},
    ("cathsap", 3): {"pci", "bifurcation", "cto", "pci_complications"},
    ("cathsap", 4): {"pci_complications", "cardiogenic_shock", "pci"},
    ("cathsap", 5): {"pci", "cto", "bifurcation", "aortic_stenosis", "mitral", "valvular", "congenital"},
    ("cathsap", 6): {"basic_science"},
    ("cathsap", 7): {"anatomy"},
    ("cathsap", 8): {"pharmacology"},
    ("cathsap", 9): {"imaging"},
}
HUB_FACTOR = 5  # a passage is a hub if retrieved for >= HUB_FACTOR x the average number of questions


def paired_ci(b, c, n, z=1.96):
    """95% CI for a paired difference in proportions: (c - b) / n, where c = wrong->right
    and b = right->wrong."""
    d = (c - b) / n
    se = np.sqrt(max(b + c - (c - b) ** 2 / n, 0)) / n
    return d - z * se, d + z * se


def load_contexts(path, questions):
    if not path.exists():
        sys.exit(f"{path} not found: run the RAG arm (or `pipeline.py --tag rag --rag --dry-run`) first")
    ctx = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            ctx[r["id"]] = r["sources"]
    key = lambda s: (s["source"], s["chunk_id"])  # noqa: E731
    counts = Counter(key(s) for srcs in ctx.values() for s in srcs)
    mean_uses = np.mean(list(counts.values()))
    hubs = {k for k, v in counts.items() if v >= HUB_FACTOR * mean_uses}
    rows = []
    for q in questions.itertuples():
        srcs = ctx.get(q.id, [])
        exp = EXPECTED.get((q.bank, study.module_number(q.module)))
        topics = [s["source"].split("/")[0] for s in srcs]
        dense = [s.get("score") or 0 for s in srcs]
        rows.append({
            "id": q.id, "bank": q.bank, "module": study.module_label(q.bank, q.module), "has_figure": q.has_figure,
            "n_passages": len(srcs),
            "topic_match": sum(t in exp for t in topics) if exp else np.nan,
            "hub_passages": sum(key(s) in hubs for s in srcs),
            "top_score": max(dense) if dense else np.nan,
        })
    hub_tab = pd.DataFrame([{"source": k[0], "chunk_id": k[1], "questions": v} for k, v in counts.most_common()
                            if k in hubs])
    return pd.DataFrame(rows), hub_tab, mean_uses


def per_model(base, rag, noise):
    keep = ["model", "id", "correct", "cost", "prompt_tokens"]
    m = base[keep].merge(rag[keep], on=["model", "id"], suffixes=("_base", "_rag"))
    rows = []
    for mod, g in m.groupby("model"):
        a, b = g["correct_base"].values.astype(bool), g["correct_rag"].values.astype(bool)
        helped, hurt = int((~a & b).sum()), int((a & ~b).sum())
        _, _, p = study.mcnemar(b, a)
        n = len(g)
        lo, hi = paired_ci(hurt, helped, n)
        cb = g["cost_base"].sum() / n * PER
        cr = g["cost_rag"].sum() / n * PER
        gain = (b.mean() - a.mean()) * PER
        row = {
            "model": mod, "name": name(mod), "n": n,
            "accuracy_base": a.mean(), "accuracy_rag": b.mean(),
            "change_points": (b.mean() - a.mean()) * 100, "change_ci_low": lo * 100, "change_ci_high": hi * 100,
            "helped": helped, "hurt": hurt, "p_mcnemar": p,
            "cost_base_per_1000": cb, "cost_rag_per_1000": cr, "extra_cost_per_1000": cr - cb,
            "cost_ratio": cr / cb if cb else np.nan,
            "extra_prompt_tokens_mean": (g["prompt_tokens_rag"] - g["prompt_tokens_base"]).mean(),
            "extra_cost_per_extra_correct": (cr - cb) / gain if gain > 0 else np.nan,
        }
        if noise is not None:
            nz = base[["model", "id", "correct"]].merge(noise[["model", "id", "correct"]], on=["model", "id"],
                                                        suffixes=("_a", "_b"))
            nz = nz[nz["model"] == mod]
            x, y = nz["correct_a"].values.astype(bool), nz["correct_b"].values.astype(bool)
            row["noise_change_points"] = (y.mean() - x.mean()) * 100
            row["noise_flips"] = int((x != y).sum())
            row["rag_flips"] = helped + hurt
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("change_points").reset_index(drop=True)
    out["p_holm"] = study.holm(out["p_mcnemar"])
    return out, m


def outcomes(m, pq):
    """Every (model, question) pair labelled helped / hurt / stayed, joined to passage quality."""
    a, b = m["correct_base"].astype(bool), m["correct_rag"].astype(bool)
    o = m[["model", "id"]].copy()
    o["outcome"] = np.select([~a & b, a & ~b, a & b], ["helped", "hurt", "stayed right"], "stayed wrong")
    o["base_right"] = a.values
    return o.merge(pq, on="id")


def by_relevance(o):
    o = o[o["topic_match"].notna()].copy()
    o["match_group"] = pd.cut(o["topic_match"], bins=[-1, 0, 2, 5], labels=["0 of 5", "1-2 of 5", "3-5 of 5"])
    rows = []
    for grp, g in o.groupby("match_group", observed=True):
        right, wrong = g[g["base_right"]], g[~g["base_right"]]
        rows.append({
            "topic_match": grp, "pairs": len(g), "questions": g["id"].nunique(),
            "hurt_rate_if_right": (right["outcome"] == "hurt").mean(),
            "helped_rate_if_wrong": (wrong["outcome"] == "helped").mean(),
            "hurt": int((g["outcome"] == "hurt").sum()), "helped": int((g["outcome"] == "helped").sum()),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures

def fig_effect(pm, outdir, base, rag):
    p = pm.sort_values("change_points")
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(p) + 1.5))
    y = np.arange(len(p))
    ax.axvline(0, color=plotstyle.FAINT, lw=1)
    if "noise_change_points" in p:
        band = p["noise_change_points"].abs().max()
        ax.axvspan(-band, band, color=plotstyle.LIGHT, alpha=0.45, lw=0)
    for i, (_, r) in enumerate(p.iterrows()):
        c = plotstyle.RED if r["change_points"] < 0 else plotstyle.GREEN
        ax.plot([r["change_ci_low"], r["change_ci_high"]], [i, i], color=c, alpha=0.45, lw=1.6)
        ax.scatter(r["change_points"], i, s=24, color=c, zorder=3)
    ax.set_yticks(y, p["name"])
    ax.set_xlabel(f"Accuracy change with retrieval, points ({rag} minus {base}), 95% CI")
    ax.grid(axis="x")
    sub = "Shaded: the largest change any model showed between two identical runs without retrieval."
    plotstyle.title_block(ax, "Effect of retrieval on accuracy", sub)
    plotstyle.save(fig, outdir, "rag_effect")


def fig_cost(pm, outdir):
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.axhline(0, color=plotstyle.FAINT, lw=1)
    for _, r in pm.iterrows():
        ax.scatter(r["extra_cost_per_1000"], r["change_points"], s=26, color=study.color(r["model"]), zorder=3)
        ax.annotate(r["name"], (r["extra_cost_per_1000"], r["change_points"]), xytext=(4, -3),
                    textcoords="offset points", fontsize=6.4, color=plotstyle.MUTED)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.2f}" if x < 1 else f"${x:,.0f}"))
    ax.set_xlabel("Extra cost of retrieval per 1,000 questions (log scale)")
    ax.set_ylabel("Accuracy change (points)")
    ax.grid(True)
    plotstyle.title_block(ax, "What retrieval costs and what it buys",
                          "Each point is one model. Above the line: retrieval helped; below: it hurt.")
    plotstyle.save(fig, outdir, "rag_cost")


def noise_rates(base, noise):
    """Hurt and helped rates between two identical runs without retrieval (pooled)."""
    nz = base[["model", "id", "correct"]].merge(noise[["model", "id", "correct"]], on=["model", "id"])
    a, b = nz["correct_x"].astype(bool), nz["correct_y"].astype(bool)
    return (a & ~b).sum() / a.sum(), (~a & b).sum() / (~a).sum()


def fig_relevance(rel, outdir, noise=None):
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    x = np.arange(len(rel))
    w = 0.36
    ax.bar(x - w / 2, rel["hurt_rate_if_right"] * 100, w, color=plotstyle.RED, label="Hurt (was right, now wrong)")
    ax.bar(x + w / 2, rel["helped_rate_if_wrong"] * 100, w, color=plotstyle.GREEN, label="Helped (was wrong, now right)")
    ax.set_xticks(x, [f"{t}\n({q} questions)" for t, q in zip(rel["topic_match"], rel["questions"])])
    ax.set_xlabel("Retrieved passages from a topic that fits the question's module")
    ax.set_ylabel("% of eligible answers")
    ax.grid(axis="y")
    sub = "Hurt: share of answers that were right without retrieval. Helped: share that were wrong."
    if noise is not None:
        hurt0, helped0 = noise
        ax.axhline(hurt0 * 100, color=plotstyle.RED, ls="--", lw=1)
        ax.axhline(helped0 * 100, color=plotstyle.GREEN, ls="--", lw=1)
        sub += "\nDashed: the same rates between two identical runs without retrieval."
    ax.set_ylim(0, max(rel["helped_rate_if_wrong"].max() * 100, 30) * 1.3)
    ax.legend(loc="upper left", ncol=2)
    plotstyle.title_block(ax, "Passage relevance and changed answers", sub)
    plotstyle.save(fig, outdir, "rag_relevance")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rag", default="rag")
    ap.add_argument("--base", default="run1")
    ap.add_argument("--noise", default="run2", help="second plain run for the noise yardstick ('' to skip)")
    ap.add_argument("--results", default=str(study.RESULTS))
    ap.add_argument("--contexts", default=None, help="default: outputs/<rag>/contexts.jsonl")
    ap.add_argument("--out-name", default="rag")
    args = ap.parse_args()

    plotstyle.apply()
    rag = study.load(args.rag, args.results)
    base = study.load(args.base, args.results)
    base = base[base["model"].isin(rag["model"].unique()) & base["id"].isin(rag["id"].unique())]
    noise = None
    if args.noise:
        all_tags = pd.read_csv(args.results, usecols=["tag"])["tag"].unique()
        if args.noise in all_tags:
            noise = study.load(args.noise, args.results)
    tdir = study.TABLES / args.out_name
    fdir = study.FIGURES / args.out_name
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    questions = rag.groupby("id")[["bank", "module", "has_figure"]].first().reset_index()
    ctx_path = Path(args.contexts) if args.contexts else ROOT / "outputs" / args.rag / "contexts.jsonl"
    pq, hubs, mean_uses = load_contexts(ctx_path, questions)

    pm, m = per_model(base, rag, noise)
    o = outcomes(m, pq)
    rel = by_relevance(o)
    agg = o.groupby("id")["outcome"].value_counts().unstack(fill_value=0)
    pq = pq.merge(agg, left_on="id", right_index=True, how="left")

    pm.to_csv(tdir / "per_model.csv", index=False)
    pq.to_csv(tdir / "per_question.csv", index=False)
    rel.to_csv(tdir / "by_relevance.csv", index=False)
    hubs.to_csv(tdir / "hubs.csv", index=False)
    fig_effect(pm, fdir, args.base, args.rag)
    fig_cost(pm, fdir)
    nrates = noise_rates(base, noise) if noise is not None else None
    fig_relevance(rel, fdir, nrates)
    if nrates:
        print(f"run-to-run baseline ({args.base} vs {args.noise}): hurt {nrates[0]:.1%} of right answers, "
              f"helped {nrates[1]:.1%} of wrong answers")

    print(f"\n{args.rag} vs {args.base}: {m['id'].nunique()} questions x {m['model'].nunique()} models\n")
    noise_hdr = f" {'flips':>5s} {'noise':>5s}" if noise is not None else ""
    print(f"{'model':20s} {'base':>6s} {'rag':>6s} {'change':>7s} {'95% CI':>13s} {'help':>5s} {'hurt':>5s}"
          f"{noise_hdr} {'p_holm':>7s} {'+$/1000':>8s} {'x cost':>6s}")
    for _, r in pm.iterrows():
        nz = f" {r['rag_flips']:5d} {r['noise_flips']:5d}" if noise is not None else ""
        print(f"{r['name']:20s} {r['accuracy_base']:6.1%} {r['accuracy_rag']:6.1%} {r['change_points']:+6.1f} "
              f"{r['change_ci_low']:+6.1f}..{r['change_ci_high']:+5.1f} {r['helped']:5d} {r['hurt']:5d}{nz} "
              f"{r['p_holm']:7.3f} {r['extra_cost_per_1000']:8.2f} {r['cost_ratio']:6.2f}")
    print(f"\npassages: {len(pq)} questions; topic match (of 5): "
          + ", ".join(f"{k}: {v}" for k, v in pq['topic_match'].value_counts(dropna=False).sort_index().items()))
    print(f"hub passages (retrieved for >= {HUB_FACTOR}x the average {mean_uses:.1f} questions): {len(hubs)}; "
          f"questions with at least one: {(pq['hub_passages'] > 0).sum()}")
    print("\nby topic match (all models pooled):")
    for _, r in rel.iterrows():
        print(f"  {r['topic_match']:>9s}: {r['questions']:4d} questions  hurt {r['hurt_rate_if_right']:6.1%} of right answers  "
              f"helped {r['helped_rate_if_wrong']:6.1%} of wrong answers")
    print(f"tables -> {tdir}\nfigures -> {fdir}")


if __name__ == "__main__":
    main()
