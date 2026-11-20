"""Question-bank comparison for the nine models in the CRT abstract.

The abstract reports accuracy on the general (ACCSAP) and interventional
(CATHSAP) banks. This script supplies the statistics behind those statements:

  * accuracy by model and bank with 95% Wilson intervals;
  * pairwise exact McNemar tests among the four strongest LLMs, overall and
    within each bank;
  * the bank difference, estimated four ways: crude, naive interval,
    module-clustered bootstrap, and adjusted for model with module-clustered
    standard errors;
  * a module-level sensitivity analysis and an item-level description of
    panel difficulty.

Every input is a stored result file. No model calls are made.

    python scripts/domain_analysis.py

Writes outputs/domain_by_model.csv, domain_by_module.csv, domain_tests.csv,
domain_mcnemar.csv and domain_mcnemar_by_bank.csv, and prints the numbers used
in the abstract.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

EXCLUDED = {"accsap-m11-q030"}  # adjudication returned no valid option; not analysable
BANKS = ("accsap", "cathsap")
JEV = "jev-1.14"
TOP_N = 4


def wilson(ok, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = ok / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


def newcombe(p1, n1, p2, n2):
    """Newcombe hybrid-score interval for the difference of two proportions."""
    l1, u1 = wilson(round(p1 * n1), n1)
    l2, u2 = wilson(round(p2 * n2), n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lo, hi


def mcnemar_exact(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(graded_path, jev_path):
    g = pd.read_csv(graded_path)
    g = g[~g["id"].isin(EXCLUDED)].copy()
    g["model"] = g["responder"].str.rsplit("/", n=1).str[-1]
    g["correct"] = g["correct"].astype(int)
    g = g[["id", "bank", "module", "model", "correct"]]

    j = pd.read_csv(jev_path)
    j = j[~j["id"].isin(EXCLUDED)].copy()
    j["model"] = JEV
    j["correct"] = j["correct"].astype(int)
    j = j[["id", "bank", "module", "model", "correct"]]

    d = pd.concat([g, j], ignore_index=True)
    counts = d.groupby("bank")["id"].nunique().to_dict()
    if d["id"].nunique() != 827 or counts != {"accsap": 438, "cathsap": 389}:
        raise SystemExit(f"unexpected analysis set: {d['id'].nunique()} items, {counts}")
    return d


def by_model(d):
    out = []
    for model, sub in d.groupby("model"):
        ok = int(sub["correct"].sum())
        n = len(sub)
        lo, hi = wilson(ok, n)
        rec = {
            "model": model,
            "n": n,
            "correct": ok,
            "accuracy": ok / n,
            "ci95_lo": lo,
            "ci95_hi": hi,
        }
        for bank in BANKS:
            b = sub[sub["bank"] == bank]
            bok = int(b["correct"].sum())
            blo, bhi = wilson(bok, len(b))
            rec[f"{bank}_n"] = len(b)
            rec[f"{bank}_correct"] = bok
            rec[f"{bank}_accuracy"] = bok / len(b)
            rec[f"{bank}_ci95_lo"] = blo
            rec[f"{bank}_ci95_hi"] = bhi
        rec["diff_pp"] = 100 * (rec["accsap_accuracy"] - rec["cathsap_accuracy"])
        out.append(rec)
    return pd.DataFrame(out).sort_values("accuracy", ascending=False)


def top_four_mcnemar(d, top, bank=None):
    sub = d if bank is None else d[d["bank"] == bank]
    wide = (
        sub[sub["model"].isin(top)]
        .pivot_table(index="id", columns="model", values="correct")
        .astype(int)
    )
    rows = []
    for i, a in enumerate(top):
        for b in top[i + 1 :]:
            n10 = int(((wide[a] == 1) & (wide[b] == 0)).sum())
            n01 = int(((wide[a] == 0) & (wide[b] == 1)).sum())
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "a_only": n10,
                    "b_only": n01,
                    "p_value": mcnemar_exact(n10, n01),
                }
            )
    return pd.DataFrame(rows)


def cluster_bootstrap(d, reps, seed):
    """Resample modules within each bank, keeping the design fixed."""
    rng = np.random.default_rng(seed)
    agg = d.groupby(["bank", "module"])["correct"].agg(["sum", "count"])
    modules = {b: agg.loc[b].index.to_numpy() for b in BANKS}
    draws = np.empty(reps)
    for r in range(reps):
        num = den = 0.0
        for b in BANKS:
            pick = rng.integers(0, len(modules[b]), len(modules[b]))
            sub = agg.loc[b].iloc[pick]
            num += sub["sum"].sum()
            den += sub["count"].sum()
            if b == "accsap":
                pa, na = sub["sum"].sum(), sub["count"].sum()
            else:
                pc, nc = sub["sum"].sum(), sub["count"].sum()
        draws[r] = pa / na - pc / nc
    return np.percentile(draws, [2.5, 97.5])


def design(d):
    x = pd.get_dummies(d["model"], drop_first=True).astype(float)
    x.insert(0, "cathsap", (d["bank"] == "cathsap").astype(float).to_numpy())
    x.insert(0, "const", 1.0)
    return x.to_numpy(), d["correct"].to_numpy(float), d["module"].to_numpy()


def cluster_robust_ols(y, X, groups):
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((k, k))
    for g in np.unique(groups):
        m = groups == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    V = xtx_inv @ meat @ xtx_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    return beta, np.sqrt(np.diag(V)), G


def cluster_robust_logit(y, X, groups):
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = expit(X @ beta)
        w = np.clip(p * (1 - p), 1e-9, None)
        z = X @ beta + (y - p) / w
        sw = np.sqrt(w)
        new = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)[0]
        if np.max(np.abs(new - beta)) < 1e-10:
            beta = new
            break
        beta = new
    p = expit(X @ beta)
    w = np.clip(p * (1 - p), 1e-9, None)
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    resid = y - p
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        m = groups == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    n, k = X.shape
    V = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - k))
    return beta, np.sqrt(np.diag(V)), G


def adjusted(d, label):
    X, y, groups = design(d)
    beta, se, G = cluster_robust_ols(y, X, groups)
    b, s = beta[1], se[1]
    df = G - 1
    tcrit = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(abs(b / s), df)

    lb, lse, _ = cluster_robust_logit(y, X, groups)
    lor, lse_c = lb[1], lse[1]
    lor_lo, lor_hi = math.exp(lor - tcrit * lse_c), math.exp(lor + tcrit * lse_c)
    p_logit = 2 * stats.t.sf(abs(lor / lse_c), df)

    # average marginal effect: toggle the bank for every answer, not only the
    # answers that happen to come from that bank
    x1 = X.copy()
    x1[:, 1] = 1
    x0 = X.copy()
    x0[:, 1] = 0
    ame = float((expit(x1 @ lb) - expit(x0 @ lb)).mean())

    return [
        {
            "test": f"adjusted difference, {label} (pp)",
            "estimate": 100 * b,
            "ci_lo": 100 * (b - tcrit * s),
            "ci_hi": 100 * (b + tcrit * s),
            "p_value": p,
            "note": f"linear probability model, model fixed effects, {G} module clusters, t df={df}",
        },
        {
            "test": f"adjusted odds ratio, {label}",
            "estimate": math.exp(lor),
            "ci_lo": lor_lo,
            "ci_hi": lor_hi,
            "p_value": p_logit,
            "note": f"logistic regression, model fixed effects, {G} module clusters",
        },
        {
            "test": f"adjusted marginal difference, {label} (pp)",
            "estimate": 100 * ame,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "p_value": np.nan,
            "note": "average marginal effect from the logistic fit; interval from the linear model",
        },
    ]


def module_table(d):
    llm = d[d["model"] != JEV]
    rows = []
    for (bank, module), sub in llm.groupby(["bank", "module"]):
        per_item = sub.groupby("id")["correct"].sum()
        rows.append(
            {
                "bank": bank,
                "module": module,
                "n_items": len(per_item),
                "panel_accuracy": sub["correct"].mean(),
                "all8_correct_share": (per_item == 8).mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["bank", "panel_accuracy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graded", default="outputs/mcq_graded_regraded.csv")
    ap.add_argument("--jev", default="outputs/mcq_jev.csv")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261118)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    d = load(args.graded, args.jev)

    models = by_model(d)
    models.to_csv(outdir / "domain_by_model.csv", index=False)

    llm = d[d["model"] != JEV]
    top = models[models["model"] != JEV]["model"].head(TOP_N).tolist()
    mc = top_four_mcnemar(d, top)
    mc.to_csv(outdir / "domain_mcnemar.csv", index=False)
    mc_bank = pd.concat(
        [top_four_mcnemar(d, top, bank=b).assign(bank=b) for b in BANKS],
        ignore_index=True,
    )[["bank", "model_a", "model_b", "a_only", "b_only", "p_value"]]
    mc_bank.to_csv(outdir / "domain_mcnemar_by_bank.csv", index=False)

    acc = llm[llm["bank"] == "accsap"]["correct"]
    cat = llm[llm["bank"] == "cathsap"]["correct"]
    p_acc, p_cat = acc.mean(), cat.mean()
    crude = 100 * (p_acc - p_cat)
    naive_lo, naive_hi = (100 * v for v in newcombe(p_acc, len(acc), p_cat, len(cat)))
    boot_lo, boot_hi = (100 * v for v in cluster_bootstrap(llm, args.bootstrap, args.seed))

    # per-model direction across all nine models
    diffs = models.set_index("model")["diff_pp"]
    sign_p = stats.binomtest(int((diffs > 0).sum()), len(diffs), 0.5, alternative="greater").pvalue

    # module-level sensitivity
    mt = module_table(d)
    mt.to_csv(outdir / "domain_by_module.csv", index=False)
    a_mod = mt[mt["bank"] == "accsap"]["panel_accuracy"]
    c_mod = mt[mt["bank"] == "cathsap"]["panel_accuracy"]
    mw = stats.mannwhitneyu(c_mod, a_mod, alternative="less")

    # item-level panel difficulty
    per_item = llm.groupby(["id", "bank"])["correct"].sum().reset_index()
    item_a = per_item[per_item["bank"] == "accsap"]["correct"]
    item_c = per_item[per_item["bank"] == "cathsap"]["correct"]
    item_p = stats.mannwhitneyu(item_c, item_a, alternative="less").pvalue

    tests = [
        {
            "test": "crude difference, 8 LLMs (pp)",
            "estimate": crude,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "p_value": np.nan,
            "note": f"ACCSAP {100*p_acc:.1f}% vs CATHSAP {100*p_cat:.1f}%, {len(acc)} vs {len(cat)} answers",
        },
        {
            "test": "naive 95% CI (pp)",
            "estimate": crude,
            "ci_lo": naive_lo,
            "ci_hi": naive_hi,
            "p_value": np.nan,
            "note": "Newcombe hybrid score interval; ignores clustering within modules",
        },
        {
            "test": "module-clustered 95% CI (pp)",
            "estimate": crude,
            "ci_lo": boot_lo,
            "ci_hi": boot_hi,
            "p_value": np.nan,
            "note": f"stratified cluster bootstrap, {args.bootstrap} resamples of 21 modules",
        },
        {
            "test": "module means, ACCSAP vs CATHSAP",
            "estimate": 100 * (a_mod.mean() - c_mod.mean()),
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "p_value": mw.pvalue,
            "note": f"{len(a_mod)} vs {len(c_mod)} modules; Mann-Whitney one-sided",
        },
        {
            "test": "models lower on CATHSAP",
            "estimate": int((diffs > 0).sum()),
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "p_value": sign_p,
            "note": f"of {len(diffs)} models; exact one-sided sign test",
        },
        {
            "test": "items answered correctly by all 8 LLMs",
            "estimate": 100 * ((item_a == 8).mean() - (item_c == 8).mean()),
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "p_value": item_p,
            "note": f"ACCSAP {100*(item_a==8).mean():.1f}% vs CATHSAP {100*(item_c==8).mean():.1f}%; Mann-Whitney one-sided",
        },
    ]
    tests += adjusted(llm, "8 LLMs")
    tests += adjusted(d, "9 models")
    tests = pd.DataFrame(tests)
    tests.to_csv(outdir / "domain_tests.csv", index=False)

    # ---- printed summary -------------------------------------------------
    print("Analysis set:", d["id"].nunique(), "items;", d.groupby("bank")["id"].nunique().to_dict())
    print(f"\n{'model':26s} {'all':>7s} {'ACCSAP':>7s} {'CATHSAP':>8s} {'diff':>7s}")
    for _, r in models.iterrows():
        print(
            f"{r['model']:26s} {100*r['accuracy']:6.1f}% {100*r['accsap_accuracy']:6.1f}% "
            f"{100*r['cathsap_accuracy']:7.1f}% {r['diff_pp']:6.1f}"
        )

    print(f"\nTop {TOP_N} pairwise exact McNemar:")
    for _, r in mc.iterrows():
        print(f"  {r['model_a']:18s} vs {r['model_b']:18s} b={r['a_only']:2d} c={r['b_only']:2d} p={r['p_value']:.3f}")
    for bank in BANKS:
        sub = mc_bank[mc_bank["bank"] == bank]
        print(f"  {bank:8s} p range {sub['p_value'].min():.3f} to {sub['p_value'].max():.3f}")

    print(f"\nBank difference, 8 LLMs: {crude:.1f} pp")
    print(f"  naive 95% CI          {naive_lo:.1f} to {naive_hi:.1f}")
    print(f"  module-cluster 95% CI {boot_lo:.1f} to {boot_hi:.1f}")
    adj = tests[tests["test"].str.startswith("adjusted")]
    for _, r in adj.iterrows():
        ci = "" if math.isnan(r["ci_lo"]) else f" (95% CI {r['ci_lo']:.2f} to {r['ci_hi']:.2f})"
        p = "" if math.isnan(r["p_value"]) else f", p={r['p_value']:.4f}"
        print(f"  {r['test']:42s} {r['estimate']:.3f}{ci}{p}")
    print(f"\nModules: ACCSAP {a_mod.mean():.3f} vs CATHSAP {c_mod.mean():.3f}, "
          f"Mann-Whitney p={mw.pvalue:.4f}")
    print(f"Items all eight correct: ACCSAP {100*(item_a==8).mean():.1f}% vs "
          f"CATHSAP {100*(item_c==8).mean():.1f}%, p={item_p:.4f}")
    print(f"\nwrote domain_by_model.csv, domain_by_module.csv, domain_tests.csv, "
          f"domain_mcnemar.csv and domain_mcnemar_by_bank.csv to {outdir}/")


if __name__ == "__main__":
    main()
