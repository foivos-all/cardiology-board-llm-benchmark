import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plotstyle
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


def mod_label(m):
    return MOD_LABEL.get(m, m.split(". ", 1)[-1])

def main():
    plotstyle.apply()
    ap = argparse.ArgumentParser()
    ap.add_argument("--graded", default="outputs/mcq_graded.csv")
    ap.add_argument("--council", default="outputs/mcq_council.csv")
    ap.add_argument("--jev", default="outputs/mcq_jev.csv")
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

    jev_rows = {}
    if Path(args.jev).exists():
        for r in csv.DictReader(open(args.jev, newline="", encoding="utf-8")):
            if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0:
                jev_rows[r["id"]] = r
        jev_ids = [q for q in ids if q in jev_rows]
        jev_ok = sum(int(jev_rows[q]["correct"]) for q in jev_ids)
        jev_n = len(jev_ids)
    else:
        jev_ids, jev_ok, jev_n = [], 0, 0

    best_model, best_ok = max(single.items(), key=lambda kv: kv[1])
    b = sum(1 for q in ids if council[q]["judge_correct"] == "1" and drafts[q].get(best_model) != council[q]["answer"])
    c = sum(1 for q in ids if council[q]["judge_correct"] == "0" and drafts[q].get(best_model) == council[q]["answer"])

    print(f"aligned questions: {n}  (council rows: {len(council)})")
    print(f"{'strategy':28s} {'n':>5s} {'acc':>7s} {'95% CI':>16s}")
    singles_sorted = sorted(single.items(), key=lambda kv: -kv[1])
    for m, ok in singles_sorted:
        r = row(ok, n)
        print(f"{short(m):28s} {n:5d} {r['accuracy']:7.1%}   [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]")
    if jev_n:
        r = row(jev_ok, jev_n)
        print(f"{'jev-1.14 (zero-shot)':28s} {jev_n:5d} {r['accuracy']:7.1%}   [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]")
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
        if jev_n:
            r = row(jev_ok, jev_n)
            w.writerow(["jev-1.14", jev_n, jev_ok, r["accuracy"], r["ci95_lo"], r["ci95_hi"]])
        for name, ok in [("majority_vote", mv_ok), ("judge_no_review", raw_ok), ("council", council_ok), ("oracle", oracle)]:
            r = row(ok, n)
            w.writerow([name, n, ok, r["accuracy"], r["ci95_lo"], r["ci95_hi"]])

    labels = [short(m) for m, _ in singles_sorted] + ["majority vote", "judge (no review)", "council"]
    values = [ok / n for _, ok in singles_sorted] + [mv_ok / n, raw_ok / n, council_ok / n]
    colors = ["#6F7B87"] * len(singles_sorted) + ["#c68b3c", "#8a6bb0", "#2e8b57"]
    counts = [n] * len(labels)
    if jev_n:
        labels.insert(len(singles_sorted), "jev-1.14 (zero-shot)")
        values.insert(len(singles_sorted), jev_ok / jev_n)
        colors.insert(len(singles_sorted), "#c96a5a")
        counts.insert(len(singles_sorted), jev_n)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = list(range(len(labels)))
    for i, (v, c) in enumerate(zip(values, colors)):
        lo, hi = wilson(int(round(v * counts[i])), counts[i])
        ax.plot([lo, hi], [i, i], color=c, lw=1.6, solid_capstyle="round", alpha=0.55, zorder=2)
        ax.scatter([v], [i], s=46, color=c, edgecolor="white", linewidth=0.7, zorder=3)
        ax.text(1.012, i, f"{round(v, 4):.1%}", va="center", ha="left", fontsize=8, color="#333333", clip_on=False)
    ax.axvline(single[best_model] / n, color="#555555", ls=(0, (4, 4)), lw=0.9, zorder=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.70, 1.0)
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy (exact letter match), 95% Wilson intervals")
    ax.set_title(f"Accuracy by strategy, n = {n} questions")
    for side in ("left",):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    savefig(fig, outdir, "council_headline")

    if jev_n:
        confs, pk, oks = [], [], []
        for q in jev_ids:
            r = jev_rows[q]
            probs = json.loads(r["probabilities"]) if r.get("probabilities") else {}
            confs.append(float(r["confidence"]))
            pk.append(float(probs.get(r["answer"], 0.0)))
            oks.append(int(r["correct"]))
        brier = sum((p - 1.0) ** 2 for p in pk) / jev_n
        bins = [[] for _ in range(10)]
        for c, o in zip(confs, oks):
            bins[min(int(c * 10), 9)].append((c, o))
        ece = 0.0
        pts = []
        for b in bins:
            if not b:
                continue
            mc = sum(c for c, _ in b) / len(b)
            ma = sum(o for _, o in b) / len(b)
            ece += len(b) / jev_n * abs(ma - mc)
            pts.append((mc, ma, len(b)))
        acc = jev_ok / jev_n
        print(f"\njev calibration: acc={acc:.1%} mean_conf={sum(confs) / jev_n:.1%} ECE={ece:.1%} Brier={brier:.3f}")
        print(
            f"  mean conf when correct: {sum(c for c, o in zip(confs, oks) if o) / max(1, jev_ok):.1%}  "
            f"when wrong: {sum(c for c, o in zip(confs, oks) if not o) / max(1, jev_n - jev_ok):.1%}"
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
        ax1.plot([0, 1], [0, 1], ls=(0, (4, 4)), lw=0.9, color="#888888", zorder=2)
        ax1.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color="#3B7EA1",
            lw=1.2,
            marker="o",
            ms=4.5,
            mfc="white",
            mew=1.2,
            zorder=3,
        )
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_xlabel("stated confidence")
        ax1.set_ylabel("observed accuracy")
        ax1.set_title("Reliability", fontsize=10)
        ax1.text(
            0.03,
            0.94,
            f"ECE {ece:.1%}\nBrier {brier:.3f}\nmean conf. {sum(confs) / jev_n:.0%}",
            va="top",
            ha="left",
            fontsize=8,
            color="#444444",
        )
        plotstyle.panel_letter(ax1, "A")

        edges = [i / 20 for i in range(21)]
        ax2.hist(
            [c for c, o in zip(confs, oks) if o],
            bins=edges,
            color="#4E8F5C",
            alpha=0.85,
            edgecolor="white",
            linewidth=0.6,
            label="correct",
            zorder=3,
        )
        ax2.hist(
            [c for c, o in zip(confs, oks) if not o],
            bins=edges,
            color="#B5443C",
            alpha=0.85,
            edgecolor="white",
            linewidth=0.6,
            label="wrong",
            zorder=4,
        )
        ax2.set_xlabel("stated confidence")
        ax2.set_ylabel("questions")
        ax2.set_xlim(0, 1)
        ax2.set_title(f"Stated confidence, n = {jev_n}", fontsize=10)
        ax2.legend(loc="upper left")
        plotstyle.panel_letter(ax2, "B")
        fig.tight_layout()
        savefig(fig, outdir, "jev_calibration")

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
        fig, ax = plt.subplots(figsize=(6.8, 2.9))
        cols = ["#8C8C8C", "#C98A3E", "#7E6BA8", "#4E8F5C"]
        yy = list(range(len(names)))
        for i, (v, c) in enumerate(zip(vals, cols)):
            lo, hi = wilson(int(round(v * cn)), cn)
            ax.plot([lo, hi], [i, i], color=c, lw=1.6, alpha=0.55, solid_capstyle="round", zorder=2)
            ax.scatter([v], [i], s=46, color=c, edgecolor="white", linewidth=0.7, zorder=3)
            ax.text(hi + 0.004, i, f"{round(v, 4):.1%}", va="center", ha="left", fontsize=8, color="#333333")
        ax.set_yticks(yy, names)
        ax.invert_yaxis()
        ax.set_xlim(0.76, 0.94)
        ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Accuracy on the contested subset, 95% Wilson intervals")
        ax.set_title(f"Questions where the panel disagreed, n = {cn}")
        savefig(fig, outdir, "council_contested")

    wrong_drafts = flips.get("corrected", 0) + flips.get("changed_wrong", 0) + flips.get("unchanged_wrong", 0)
    right_drafts = flips.get("unchanged_correct", 0) + flips.get("broken", 0)
    rows = [
        (
            f"draft wrong ({wrong_drafts:,})",
            [
                ("corrected", flips.get("corrected", 0), "#3E7C57"),
                ("changed, still wrong", flips.get("changed_wrong", 0), "#C98A3E"),
                ("unchanged, wrong", flips.get("unchanged_wrong", 0), "#B9B9B9"),
            ],
        ),
        (
            f"draft correct ({right_drafts:,})",
            [
                ("unchanged, correct", flips.get("unchanged_correct", 0), "#CFE3D3"),
                ("broken by review", flips.get("broken", 0), "#B5443C"),
            ],
        ),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    seen = {}
    for y, (group, parts) in enumerate(rows):
        total_g = sum(v for _, v, _ in parts)
        left = 0
        for label, v, colour in parts:
            share = v / total_g if total_g else 0
            if share:
                seen.setdefault(label, colour)
                ax.barh([y], [share], left=left, color=colour, height=0.52, zorder=3)
                txt = f"{v:,} ({share:.1%})"
                if share >= 0.09:
                    ax.text(
                        left + share / 2,
                        y,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if colour in ("#B5443C", "#3E7C57") else "#222222",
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
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlim(0, 1.005)
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.set_xlabel("share of drafts in each group")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in seen.values()]
    ax.legend(
        handles,
        list(seen),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.34),
        ncol=5,
        frameon=False,
        fontsize=7.5,
        handlelength=1.2,
        handleheight=0.9,
        columnspacing=1.2,
    )
    ax.set_title(f"Fate of {wrong_drafts + right_drafts:,} draft/revision pairs", fontsize=10.5)
    savefig(fig, outdir, "council_review_flips")

    bank_by_module = {council[q]["module"]: council[q]["bank"] for q in council}
    modules = sorted(
        set(bank_by_module),
        key=lambda s: (0 if bank_by_module[s] == "cathsap" else 1, s.split(".")[0].strip().zfill(2)),
    )
    order = [short(m) for m, _ in singles_sorted] + (["jev-1.14"] if jev_n else []) + ["council"]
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
            elif m == "jev-1.14":
                js = [q for q in qs if q in jev_rows]
                cells.append(sum(int(jev_rows[q]["correct"]) for q in js) / len(js) if js else float("nan"))
            else:
                cells.append(sum(1 for q in qs if drafts[q].get(full_of[m]) == council[q]["answer"]) / len(qs))
        grid.append(cells)

    grid_t = [list(col) for col in zip(*grid)]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_teal", ["#F7F9F8", "#CFE3DF", "#7FB3A8", "#3E7C74", "#1F4E57"])
    fig, ax = plt.subplots(figsize=(8.0, 6.1))
    im = ax.imshow(grid_t, cmap=cmap, vmin=0.55, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(order)), order, rotation=42, ha="right", fontsize=8)
    ax.set_yticks(range(len(modules)), [mod_label(m) for m in modules], fontsize=8.2)
    for i in range(len(modules)):
        for j in range(len(order)):
            v = grid_t[i][j]
            if not math.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    color="white" if v >= 0.86 else "#2A3A3A",
                )
    ax.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(modules))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3, linestyle="-")
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bank = {council[q]["module"]: council[q]["bank"] for q in council}
    n_cathsap = sum(1 for m in modules if bank.get(m) == "cathsap")
    ax.axhline(n_cathsap - 0.5, color="#222222", lw=1.3)
    ax.axvline(len(order) - 1.5, color="#222222", lw=1.3)
    ax.text(len(order) - 0.16, (n_cathsap - 1) / 2, "CATHSAP", rotation=90, va="center", ha="center", fontsize=7, color="#777777")
    ax.text(
        len(order) - 0.35,
        n_cathsap + (len(modules) - n_cathsap - 1) / 2,
        "ACCSAP",
        rotation=90,
        va="center",
        ha="center",
        fontsize=7,
        color="#777777",
    )
    cb = fig.colorbar(im, ax=ax, label="accuracy", shrink=0.62, pad=0.075)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, length=2)
    ax.set_title(f"Accuracy by module and strategy (n = {n})", fontsize=10.5)
    savefig(fig, outdir, "council_by_module")

    print(f"\nwrote outputs/council_summary.csv and figures to {outdir}/")


if __name__ == "__main__":
    main()

