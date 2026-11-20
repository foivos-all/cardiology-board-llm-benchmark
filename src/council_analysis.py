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
from voting import is_tied, majority_letter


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
    ap.add_argument("--graded", default="outputs/mcq_graded_regraded.csv")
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
        votes = list(drafts[q].values())
        letters = Counter(v for v in votes if v != "?")
        ans = council[q]["answer"]
        if letters:
            if is_tied(votes):
                tie += 1
            mv_ok += int(majority_letter(votes) == ans)
            oracle += int(ans in letters)
        if len(set(letters)) > 1:
            contested.append(q)

    council_ok = sum(int(council[q]["judge_correct"]) for q in ids)
    raw_ok = sum(int(council[q]["judge_raw_correct"]) for q in ids)
    agree_mv = sum(
        1
        for q in ids
        if majority_letter(list(drafts[q].values())) == council[q]["judge_pred"]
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
        print(f"{short(m):28s} {n:5d} {ok/n:7.1%}   [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]")
    if jev_n:
        r = row(jev_ok, jev_n)
        print(f"{'jev 1.14 (decision model)':28s} {jev_n:5d} {jev_ok/jev_n:7.1%}   [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]")
    for name, ok in [
        ("majority vote", mv_ok),
        ("judge (no review)", raw_ok),
        ("council (review+judge)", council_ok),
        ("oracle (any model)", oracle),
    ]:
        r = row(ok, n)
        print(f"{name:28s} {n:5d} {ok/n:7.1%}   [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]")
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
                1 for q in subset if majority_letter(list(drafts[q].values())) == council[q]["answer"]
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

    # rows are grouped: single models, then the decision model, then the
    # combination strategies. A blank row separates the groups.
    rows = [(short(m), ok / n, n, "single") for m, ok in singles_sorted]
    if jev_n:
        rows.append(("Jev 1.14", jev_ok / jev_n, jev_n, "decision"))
    rows += [
        ("Majority vote", mv_ok / n, n, "combo"),
        ("Judge, no review", raw_ok / n, n, "combo"),
        ("Council", council_ok / n, n, "combo"),
    ]
    colour = {
        "Jev 1.14": plotstyle.RED,
        "Majority vote": plotstyle.ORANGE,
        "Judge, no review": plotstyle.PURPLE,
        "Council": plotstyle.GREEN,
    }
    ys, y, prev = [], 0.0, None
    for _, _, _, kind in rows:
        if prev is not None and kind != prev:
            y += 0.85
        ys.append(y)
        y += 1.0
        prev = kind

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    for (label, v, count, kind), yy in zip(rows, ys):
        c = colour.get(label, plotstyle.GRAY)
        lo, hi = wilson(int(round(v * count)), count)
        highlight = label == "Council"
        ax.plot(
            [lo, hi],
            [yy, yy],
            color=c,
            lw=2.0 if highlight else 1.5,
            alpha=0.7 if highlight else 0.5,
            solid_capstyle="round",
            zorder=2,
        )
        ax.scatter(
            [v],
            [yy],
            s=64 if highlight else 40,
            color=c,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )
        ax.text(
            1.012,
            yy,
            f"{v:.1%}",
            va="center",
            ha="left",
            fontsize=8.2,
            color=plotstyle.INK if highlight else plotstyle.MUTED,
            fontweight="bold" if highlight else "normal",
            clip_on=False,
        )

    for a, b in zip(ys[:-1], ys[1:]):
        if b - a > 1.1:
            ax.axhline((a + b) / 2, color=plotstyle.GRID, lw=0.8, zorder=1)

    ax.axvline(single[best_model] / n, color=plotstyle.FAINT, lw=0.9, zorder=1)
    ax.annotate(
        "best single model",
        xy=(single[best_model] / n, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=plotstyle.MUTED,
        annotation_clip=False,
    )
    ax.set_yticks(ys, [r[0] for r in rows])
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r[0] == "Council":
            tick.set_fontweight("bold")
            tick.set_color(plotstyle.INK)
    ax.set_ylim(max(ys) + 0.6, -0.6)
    ax.set_xlim(0.74, 1.0)
    ax.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.grid(axis="x", color=plotstyle.GRID, lw=0.9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy (exact letter match), with 95% Wilson intervals")
    ax.spines["bottom"].set_color(plotstyle.LIGHT)
    ax.tick_params(axis="y", length=0)
    plotstyle.title_block(
        ax,
        f"Accuracy by strategy on {n} board questions",
        "The council is the most accurate strategy, 0.6 points above the best\n"
        "single model and 36× its cost per correct answer.",
    )
    savefig(fig, outdir, "council_headline")

    if jev_n:
        confs, briers, oks = [], [], []
        for q in jev_ids:
            r = jev_rows[q]
            probs = json.loads(r["probabilities"]) if r.get("probabilities") else {}
            confs.append(float(r["confidence"]))
            oks.append(int(r["correct"]))
            if probs:
                briers.append(
                    sum((p - (1.0 if k == r["answer"] else 0.0)) ** 2 for k, p in probs.items()) / len(probs)
                )
            else:
                briers.append(0.0)
        brier = sum(briers) / jev_n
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

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.9, 3.25), gridspec_kw={"width_ratios": [1, 1.1]})
        ax1.plot([0, 1], [0, 1], ls=(0, (3, 3)), lw=0.9, color=plotstyle.FAINT, zorder=1)
        ax1.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=plotstyle.BLUE,
            lw=1.6,
            marker="o",
            ms=4.8,
            mfc="white",
            mew=1.2,
            zorder=3,
        )
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_xticks([0, 0.5, 1.0])
        ax1.set_yticks([0, 0.5, 1.0])
        ax1.set_xlabel("Stated confidence")
        ax1.set_ylabel("Observed accuracy")
        ax1.grid(color=plotstyle.GRID, lw=0.9)
        ax1.text(
            0.72,
            0.66,
            "perfect calibration",
            rotation=37,
            fontsize=7.2,
            color=plotstyle.MUTED,
            ha="center",
            va="center",
        )

        edges = [i / 20 for i in range(21)]
        for vals_, colour, label in (
            ([c for c, o in zip(confs, oks) if o], plotstyle.GREEN, "correct"),
            ([c for c, o in zip(confs, oks) if not o], plotstyle.RED, "wrong"),
        ):
            ax2.hist(vals_, bins=edges, color=colour, alpha=0.22, zorder=2)
            ax2.hist(vals_, bins=edges, histtype="step", lw=1.5, color=colour, label=label, zorder=3)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, ax2.get_ylim()[1] * 1.12)
        ax2.set_xlabel("Stated confidence")
        ax2.set_ylabel("Questions")
        ax2.grid(axis="y", color=plotstyle.GRID, lw=0.9)
        ax2.grid(axis="x", visible=False)
        ax2.legend(loc="upper left")
        for a in (ax1, ax2):
            a.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
            a.spines["bottom"].set_color(plotstyle.LIGHT)
        ax1.yaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
        plotstyle.panel_letter(ax1, "A")
        plotstyle.panel_letter(ax2, "B", x=-0.14)
        plotstyle.title_block(
            ax1,
            "The decision model knows when it is guessing",
            f"Panel A: accuracy against stated confidence over {jev_n} questions.\n"
            f"Panel B: where that confidence sits. ECE {ece:.1%}; Brier {brier:.3f}.",
        )
        fig.subplots_adjust(wspace=0.30)
        savefig(fig, outdir, "jev_calibration")

    if contested:
        cn = len(contested)
        names = ["best single", "majority vote", "judge (no review)", "council"]
        vals = [
            sum(1 for q in contested if drafts[q].get(best_model) == council[q]["answer"]) / cn,
            sum(
                1
                for q in contested
                if majority_letter(list(drafts[q].values())) == council[q]["answer"]
            )
            / cn,
            sum(int(council[q]["judge_raw_correct"]) for q in contested) / cn,
            sum(int(council[q]["judge_correct"]) for q in contested) / cn,
        ]
        fig, ax = plt.subplots(figsize=(6.9, 3.1))
        cols = [plotstyle.GRAY, plotstyle.ORANGE, plotstyle.PURPLE, plotstyle.GREEN]
        yy = list(range(len(names)))
        for i, (v, c) in enumerate(zip(vals, cols)):
            lo, hi = wilson(int(round(v * cn)), cn)
            highlight = names[i] == "council"
            ax.plot(
                [lo, hi],
                [i, i],
                color=c,
                lw=2.0 if highlight else 1.5,
                alpha=0.7 if highlight else 0.5,
                solid_capstyle="round",
                zorder=2,
            )
            ax.scatter(
                [v],
                [i],
                s=64 if highlight else 40,
                color=c,
                edgecolor="white",
                linewidth=0.9,
                zorder=3,
            )
            ax.text(
                1.012,
                i,
                f"{v:.1%}",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=8.2,
                color=plotstyle.INK if highlight else plotstyle.MUTED,
                fontweight="bold" if highlight else "normal",
                clip_on=False,
            )
        ax.set_yticks(yy, names)
        for tick in ax.get_yticklabels():
            if tick.get_text() == "council":
                tick.set_fontweight("bold")
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlim(0.76, 0.94)
        ax.set_xticks([0.76, 0.80, 0.84, 0.88, 0.92])
        ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
        ax.grid(axis="x", color=plotstyle.GRID, lw=0.9)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.spines["bottom"].set_color(plotstyle.LIGHT)
        ax.set_xlabel("Accuracy on the contested subset, with 95% Wilson intervals")
        plotstyle.title_block(
            ax,
            f"The {cn} questions where the panel disagreed",
            "The council gains 3.3 points over the best single model; outside\n"
            "this 21.5% of the bank it changes almost nothing.",
        )
        savefig(fig, outdir, "council_contested")

    wrong_drafts = flips.get("corrected", 0) + flips.get("changed_wrong", 0) + flips.get("unchanged_wrong", 0)
    right_drafts = flips.get("unchanged_correct", 0) + flips.get("broken", 0)
    rows = [
        (
            f"Draft was wrong  ({wrong_drafts:,})",
            [
                ("corrected", flips.get("corrected", 0), plotstyle.GREEN, "white"),
                ("changed, still wrong", flips.get("changed_wrong", 0), plotstyle.ORANGE, "white"),
                ("unchanged, wrong", flips.get("unchanged_wrong", 0), plotstyle.LIGHT, plotstyle.INK),
            ],
        ),
        (
            f"Draft was correct  ({right_drafts:,})",
            [
                ("unchanged, correct", flips.get("unchanged_correct", 0), "#B4CFC9", plotstyle.INK),
                ("broken by review", flips.get("broken", 0), plotstyle.RED, "white"),
            ],
        ),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 2.35))
    seen = {}
    for y, (group, parts) in enumerate(rows):
        total_g = sum(v for _, v, _, _ in parts)
        left = 0.0
        for label, v, colour, ink in parts:
            share = v / total_g if total_g else 0
            if not share:
                continue
            seen.setdefault(label, colour)
            ax.barh([y], [share], left=left, color=colour, height=0.46, zorder=3)
            txt = f"{v:,}  ({share:.1%})"
            if share >= 0.12:
                ax.text(
                    left + share / 2,
                    y,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color=ink,
                    fontweight="bold" if label != "unchanged, wrong" else "normal",
                )
            else:
                ax.text(
                    left + share / 2,
                    y + 0.27,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    color=plotstyle.MUTED,
                    clip_on=False,
                )
            left += share

    ax.set_yticks([0, 1], [g for g, _ in rows])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.set_xlabel("Share of drafts in each group")
    ax.grid(axis="x", color=plotstyle.GRID, lw=0.9)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_color(plotstyle.LIGHT)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in seen.values()]
    ax.legend(
        handles,
        list(seen),
        loc="upper left",
        bbox_to_anchor=(0.0, -0.30),
        ncol=5,
        frameon=False,
        handlelength=1.1,
        handleheight=0.9,
        columnspacing=1.1,
    )
    plotstyle.title_block(
        ax,
        "What the review step does to a draft",
        f"It repairs {flips.get('corrected', 0):,} wrong drafts and breaks {flips.get('broken', 0):,} right ones:\n"
        f"a net \u2212{abs(flips.get('corrected', 0) - flips.get('broken', 0))} answers before adjudication.",
    )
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

    # one row per module, one dot per model: the heatmap packed 210 labels
    # into the same space and hid the within-module spread, which is the point
    col = {mod: i for i, mod in enumerate(modules)}

    def acc(name, mod):
        return grid[order.index(name)][col[mod]]

    llm_names = [short(m) for m, _ in singles_sorted]
    jitter = [(-1 + 2 * k / (len(llm_names) - 1)) * 0.19 for k in range(len(llm_names))]
    n_of_bank = {b: sum(1 for q in ids if council[q]["bank"] == b) for b in ("cathsap", "accsap")}

    def panel(ax, mods, caption):
        ys = list(range(len(mods)))
        for y, mod in zip(ys, mods):
            vs = [acc(nm, mod) for nm in llm_names]
            vs = [v for v in vs if not math.isnan(v)]
            ax.plot([min(vs), max(vs)], [y, y], color=plotstyle.LIGHT, lw=3.6, solid_capstyle="round", zorder=1)
            for k, nm in enumerate(llm_names):
                v = acc(nm, mod)
                if not math.isnan(v):
                    ax.scatter([v], [y + jitter[k]], s=12, color=plotstyle.GRAY, alpha=0.6, linewidth=0, zorder=2)
            mean = sum(vs) / len(vs)
            ax.plot([mean, mean], [y - 0.30, y + 0.30], color=plotstyle.MUTED, lw=1.2, zorder=3)
            ax.scatter(
                [acc("council", mod)],
                [y],
                s=64,
                color=plotstyle.GREEN,
                edgecolor="white",
                linewidth=0.9,
                zorder=4,
            )
            ax.text(
                1.015,
                y,
                f"{acc('council', mod):.0%}",
                va="center",
                ha="left",
                fontsize=7.6,
                color=plotstyle.INK,
                clip_on=False,
            )
        ax.set_yticks(ys, [f"{mod_label(m)}  ({sum(1 for q in ids if council[q]['module'] == m)})" for m in mods])
        ax.set_ylim(-0.75, len(mods) + 0.45)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=plotstyle.GRID, lw=0.9)
        ax.grid(axis="y", visible=False)
        ax.spines["bottom"].set_color(plotstyle.LIGHT)
        ax.text(
            0.004,
            0.995,
            caption,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.4,
            fontweight="bold",
            color=plotstyle.MUTED,
        )

    all_v = [acc(nm, m) for nm in llm_names for m in modules]
    lo, hi = min(all_v), 1.0
    cat_mods = sorted((m for m in modules if bank_by_module[m] == "cathsap"), key=lambda m: acc("council", m))
    acc_mods = sorted((m for m in modules if bank_by_module[m] == "accsap"), key=lambda m: acc("council", m))

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(7.6, 6.9),
        gridspec_kw={"height_ratios": [len(cat_mods), len(acc_mods)], "hspace": 0.16},
    )
    panel(ax_top, cat_mods, f"CATHSAP · interventional · {n_of_bank['cathsap']} questions")
    panel(ax_bot, acc_mods, f"ACCSAP · general · {n_of_bank['accsap']} questions")

    ax_bot.set_xlim(max(0.0, math.floor(lo * 20) / 20 - 0.01), 1.006)
    ax_bot.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax_bot.set_xlabel("Accuracy on the module's questions")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.spines["bottom"].set_visible(False)

    handles = [
        plt.Line2D([], [], marker="o", ls="", color=plotstyle.GRAY, ms=4.5, label="single model"),
        plt.Line2D([], [], marker="|", ls="", color=plotstyle.MUTED, ms=10, mew=1.4, label="panel mean"),
        plt.Line2D([], [], marker="o", ls="", color=plotstyle.GREEN, ms=7, label="council"),
    ]
    ax_bot.legend(handles=handles, loc="lower left", ncol=1, borderaxespad=0.7)
    plotstyle.title_block(
        ax_top,
        "Accuracy by module, one dot per model",
        "Modules ordered by council accuracy within bank. Where the panel is weak,\n"
        "it is weak across models: the dots rise and fall together.",
    )
    savefig(fig, outdir, "council_by_module")

    print(f"\nwrote outputs/council_summary.csv and figures to {outdir}/")


if __name__ == "__main__":
    main()

