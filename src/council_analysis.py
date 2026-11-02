import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import extract_letter


def wilson(ok, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = ok / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


def load_graded(path):
    latest = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0:
            latest[(r["id"], r["responder"])] = r
    return latest


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def row(ok, n):
    lo, hi = wilson(ok, n)
    return {"n": n, "correct": ok, "accuracy": round(ok / n, 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4)}


def savefig(fig, outdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)



MOD_LABEL = {
    "1. Case Selection & Managment": "Case Selection & Management",
    "3. Heart Failure & Cardiomyo...": "Heart Failure & Cardiomyopathy",
    "4. Complications": "Complications of Coronary Interventions",
    "5. Catheter-Based Management": "Catheter-Based Management (Noncoronary)",
    "7. Anatomy": "Anatomy, Variants & Pathology",
    "8. Systemic Hypertension and Hy": "Systemic Hypertension & Hypotension",
    "9. Pulmonary Circulation Disord": "Pulmonary Circulation Disorders",
    "10. Systemic Disorders Affectin": "Systemic Disorders Affecting the Circulation",
    "11. Miscellaneous Topics in Car": "Miscellaneous Topics in CV Medicine",
    "4. Valvular disease": "Valvular Disease",
}


def mod_label(m):
    return MOD_LABEL.get(m, m.split(". ", 1)[-1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graded", default="outputs/mcq_graded.csv")
    ap.add_argument("--council", default="outputs/mcq_council.csv")
    ap.add_argument("--outdir", default="outputs/figures")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    graded = load_graded(args.graded)
    council = {}
    for r in csv.DictReader(open(args.council, newline="", encoding="utf-8")):
        if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0:
            council[r["id"]] = r

    ids = sorted(set(council) & {q for q, _ in graded})
    models = sorted({m for _, m in graded})
    short = lambda m: m.rsplit("/", 1)[-1]

    drafts = defaultdict(dict)
    for (qid, m), r in graded.items():
        if qid in council:
            drafts[qid][m] = extract_letter(r["reply"])

    n = len(ids)
    single = {}
    for m in models:
        ok = sum(1 for q in ids if drafts[q].get(m) == council[q]["answer"])
        single[m] = ok

    mv_ok = tie = 0
    oracle = 0
    contested = []
    for q in ids:
        letters = Counter(v for v in drafts[q].values() if v != "?")
        ans = council[q]["answer"]
        if letters:
            top = letters.most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                tie += 1
            mv_ok += int(top[0][0] == ans)
            oracle += int(ans in letters)
        if len(set(letters)) > 1:
            contested.append(q)

    council_ok = sum(int(council[q]["judge_correct"]) for q in ids)
    raw_ok = sum(int(council[q]["judge_raw_correct"]) for q in ids)
    agree_mv = sum(
        1
        for q in ids
        if Counter(v for v in drafts[q].values() if v != "?").most_common(1)
        and Counter(v for v in drafts[q].values() if v != "?").most_common(1)[0][0] == council[q]["judge_pred"]
    )

    flips = Counter()
    for q in ids:
        rev = json.loads(council[q]["revised"]) if council[q].get("revised") else {}
        ans = council[q]["answer"]
        for m in models:
            d = drafts[q].get(m)
            r = rev.get(short(m))
            if not d or not r or "?" in (d, r):
                continue
            if d == r:
                flips["unchanged_correct" if d == ans else "unchanged_wrong"] += 1
            elif d != ans and r == ans:
                flips["corrected"] += 1
            elif d == ans and r != ans:
                flips["broken"] += 1
            else:
                flips["changed_wrong"] += 1

    best_model, best_ok = max(single.items(), key=lambda kv: kv[1])
    b = sum(1 for q in ids if council[q]["judge_correct"] == "1" and drafts[q].get(best_model) != council[q]["answer"])
    c = sum(1 for q in ids if council[q]["judge_correct"] == "0" and drafts[q].get(best_model) == council[q]["answer"])

    print(f"aligned questions: {n}  (council rows: {len(council)})")
    print(f"{'strategy':28s} {'n':>5s} {'acc':>7s} {'95% CI':>16s}")
    singles_sorted = sorted(single.items(), key=lambda kv: -kv[1])
    for m, ok in singles_sorted:
        r = row(ok, n)
        print(f"{short(m):28s} {n:5d} {r['accuracy']:7.1%}   [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]")
    for name, ok in [
        ("majority vote", mv_ok),
        ("judge (no review)", raw_ok),
        ("council (review+judge)", council_ok),
        ("oracle (any model)", oracle),
    ]:
        r = row(ok, n)
        print(f"{name:28s} {n:5d} {r['accuracy']:7.1%}   [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]")
    print(f"\nunanimous: {n - len(contested)}  contested: {len(contested)}  MV ties: {tie}")
    print(f"judge==majority: {agree_mv}/{n} ({agree_mv / n:.1%})")
    print(f"McNemar council vs {short(best_model)}: b={b} c={c} p={mcnemar_exact(b, c):.4g}")
    print(f"reviewer flips: {dict(flips)}")

    strat = []
    for label, subset in (("unanimous", [q for q in ids if q not in contested]), ("contested", contested)):
        if not subset:
            continue
        rowd = {
            "stratum": label,
            "n": len(subset),
            "best_single": sum(1 for q in subset if drafts[q].get(best_model) == council[q]["answer"]),
            "majority": sum(
                1
                for q in subset
                if Counter(v for v in drafts[q].values() if v != "?").most_common(1)
                and Counter(v for v in drafts[q].values() if v != "?").most_common(1)[0][0] == council[q]["answer"]
            ),
            "judge_no_review": sum(int(council[q]["judge_raw_correct"]) for q in subset),
            "council": sum(int(council[q]["judge_correct"]) for q in subset),
        }
        strat.append(rowd)
        print(
            f"  {label:10s} n={rowd['n']:3d} best={rowd['best_single'] / rowd['n']:.1%} "
            f"mv={rowd['majority'] / rowd['n']:.1%} raw={rowd['judge_no_review'] / rowd['n']:.1%} "
            f"council={rowd['council'] / rowd['n']:.1%}"
        )

    with open("outputs/council_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "n", "correct", "accuracy", "ci95_lo", "ci95_hi"])
        for m, ok in singles_sorted:
            r = row(ok, n)
            w.writerow([short(m), n, ok, r["accuracy"], r["ci95_lo"], r["ci95_hi"]])
        for name, ok in [("majority_vote", mv_ok), ("judge_no_review", raw_ok), ("council", council_ok), ("oracle", oracle)]:
            r = row(ok, n)
            w.writerow([name, n, ok, r["accuracy"], r["ci95_lo"], r["ci95_hi"]])

    labels = [short(m) for m, _ in singles_sorted] + ["majority vote", "judge (no review)", "council"]
    values = [ok / n for _, ok in singles_sorted] + [mv_ok / n, raw_ok / n, council_ok / n]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = ["#9aa7b8"] * len(singles_sorted) + ["#c68b3c", "#8a6bb0", "#2e8b57"]
    y = list(range(len(labels)))
    ax.barh(y, values, color=colors, zorder=3)
    for i, v in enumerate(values):
        lo, hi = wilson(int(round(v * n)), n)
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="none", ecolor="#222", capsize=3, zorder=4)
        ax.text(min(hi + 0.008, 0.985), i, f"{round(v, 4):.1%}", va="center", ha="left", fontsize=7.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.grid(axis="x", alpha=0.3, zorder=0)
    ax.set_xlabel("Accuracy (exact letter match)")
    ax.set_title(f"Single models, aggregation, and council (n={n})")
    savefig(fig, outdir, "council_headline")

    if contested:
        cn = len(contested)
        names = ["best single", "majority vote", "judge (no review)", "council"]
        vals = [
            sum(1 for q in contested if drafts[q].get(best_model) == council[q]["answer"]) / cn,
            sum(
                1
                for q in contested
                if Counter(v for v in drafts[q].values() if v != "?").most_common(1)
                and Counter(v for v in drafts[q].values() if v != "?").most_common(1)[0][0] == council[q]["answer"]
            )
            / cn,
            sum(int(council[q]["judge_raw_correct"]) for q in contested) / cn,
            sum(int(council[q]["judge_correct"]) for q in contested) / cn,
        ]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.bar(names, vals, color=["#9aa7b8", "#c68b3c", "#8a6bb0", "#2e8b57"], zorder=3)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=9)
        ax.set_ylim(0.5, 1.0)
        ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.set_title(f"Questions where models disagreed (n={cn})")
        savefig(fig, outdir, "council_contested")

    wrong_drafts = flips.get("corrected", 0) + flips.get("changed_wrong", 0) + flips.get("unchanged_wrong", 0)
    right_drafts = flips.get("unchanged_correct", 0) + flips.get("broken", 0)
    rows = [
        (
            f"draft wrong ({wrong_drafts:,})",
            [
                ("corrected", flips.get("corrected", 0), "#2e8b57"),
                ("changed, still wrong", flips.get("changed_wrong", 0), "#c68b3c"),
                ("unchanged, wrong", flips.get("unchanged_wrong", 0), "#9aa7b8"),
            ],
        ),
        (
            f"draft correct ({right_drafts:,})",
            [
                ("unchanged, correct", flips.get("unchanged_correct", 0), "#cfe3d4"),
                ("broken by review", flips.get("broken", 0), "#c0504d"),
            ],
        ),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    seen = {}
    for y, (group, parts) in enumerate(rows):
        total_g = sum(v for _, v, _ in parts)
        left = 0
        for label, v, colour in parts:
            share = v / total_g if total_g else 0
            if share:
                seen.setdefault(label, colour)
                ax.barh([y], [share], left=left, color=colour, zorder=3)
                txt = f"{v:,} ({share:.1%})"
                if share >= 0.09:
                    ax.text(
                        left + share / 2,
                        y,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if colour in ("#c0504d", "#2e8b57") else "#222222",
                        weight="bold",
                    )
                else:
                    at_right = left + share / 2 > 0.85
                    ax.text(
                        left + share - 0.012 if at_right else left + share / 2,
                        y + 0.30,
                        txt,
                        ha="right" if at_right else "center",
                        va="bottom",
                        fontsize=7.5,
                        color="#222222",
                        clip_on=False,
                    )
                left += share
    ax.set_yticks([0, 1], [g for g, _ in rows])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, 1.03)
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.set_xlabel("share of drafts in each group")
    ax.grid(axis="x", alpha=0.25, zorder=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in seen.values()]
    ax.legend(handles, list(seen), loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=5, frameon=False, fontsize=8)
    ax.set_title("What the reviewers do to correct and incorrect drafts (pair level)", fontsize=10)
    savefig(fig, outdir, "council_review_flips")

    bank_by_module = {council[q]["module"]: council[q]["bank"] for q in council}
    modules = sorted(
        set(bank_by_module),
        key=lambda s: (0 if bank_by_module[s] == "cathsap" else 1, s.split(".")[0].strip().zfill(2)),
    )
    order = [short(m) for m, _ in singles_sorted] + ["council"]
    full_of = {short(k): k for k in models}
    grid = []
    for m in order:
        cells = []
        for mod in modules:
            qs = [q for q in ids if council[q]["module"] == mod]
            if not qs:
                cells.append(float("nan"))
                continue
            if m == "council":
                cells.append(sum(int(council[q]["judge_correct"]) for q in qs) / len(qs))
            else:
                cells.append(sum(1 for q in qs if drafts[q].get(full_of[m]) == council[q]["answer"]) / len(qs))
        grid.append(cells)

    grid_t = [list(col) for col in zip(*grid)]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(grid_t, cmap="RdYlGn", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(order)), order, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(modules)), [mod_label(m) for m in modules], fontsize=8)
    for i in range(len(modules)):
        for j in range(len(order)):
            v = grid_t[i][j]
            if not math.isnan(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6.5)
    bank = {council[q]["module"]: council[q]["bank"] for q in council}
    n_cathsap = sum(1 for m in modules if bank.get(m) == "cathsap")
    ax.axhline(n_cathsap - 0.5, color="black", lw=1.2)
    ax.axvline(len(order) - 1.5, color="black", lw=1.5)
    fig.colorbar(im, ax=ax, label="accuracy", shrink=0.7)
    ax.set_title("Accuracy by module and strategy (top block: CATHSAP, bottom: ACCSAP)")
    savefig(fig, outdir, "council_by_module")

    print(f"\nwrote outputs/council_summary.csv and figures to {outdir}/")


if __name__ == "__main__":
    main()

