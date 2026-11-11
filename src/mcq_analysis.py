import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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


def load_dedup(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    best, failed = {}, set()
    for r in rows:
        key = (r["id"], r["responder"])
        if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0:
            best[key] = r
            failed.discard(key)
        else:
            failed.add(key)
    out = []
    for r in best.values():
        if r.get("reply"):
            r["pred"] = extract_letter(r["reply"])
        r["correct"] = str(int(r["pred"] == r["answer"]))
        out.append(r)
    return out, failed - set(best)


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
    ap.add_argument("--outdir", default="outputs/figures")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows, failed = load_dedup(args.graded)
    if not rows:
        raise SystemExit("no successful rows yet")
    n_pairs_needed = None

    models = sorted({r["responder"] for r in rows})
    short = lambda m: m.rsplit("/", 1)[-1]

    per_model = {}
    for r in rows:
        per_model.setdefault(r["responder"], []).append(r)

    summary = []
    for m in models:
        rs = per_model[m]
        ok = sum(int(r["correct"]) for r in rs)
        n = len(rs)
        lo, hi = wilson(ok, n)
        lats = sorted(float(r["latency_total_s"]) for r in rs)
        summary.append(
            {
                "model": m,
                "n": n,
                "correct": ok,
                "accuracy": round(ok / n, 4),
                "ci95_lo": round(lo, 4),
                "ci95_hi": round(hi, 4),
                "median_latency_s": lats[len(lats) // 2],
            }
        )
    summary.sort(key=lambda x: -x["accuracy"])

    Path("outputs/mcq_summary.csv").write_text(
        "\n".join(
            ",".join(str(v) for v in row.values())
            for row in [dict(zip(summary[0].keys(), summary[0].keys()))] + summary
        )
        + "\n",
        encoding="utf-8",
    )

    bank_of = {r["module"]: r["bank"] for r in rows}
    modules = sorted(
        set(bank_of),
        key=lambda s: (0 if bank_of[s] == "cathsap" else 1, s.split(".")[0].strip().zfill(2)),
    )
    acc_module = {}
    for r in rows:
        acc_module.setdefault((r["responder"], r["module"]), []).append(int(r["correct"]))

    print(f"{'model':26s} {'n':>5s} {'acc':>7s} {'95% CI':>16s} {'med s':>7s}")
    for s in summary:
        print(
            f"{short(s['model']):26s} {s['n']:5d} {s['accuracy']:7.1%} "
            f"   [{s['ci95_lo']:.3f}, {s['ci95_hi']:.3f}] {s['median_latency_s']:6.1f}s"
        )
    if failed:
        print(f"\nunrecovered failed pairs: {len(failed)} (excluded)")
    ambiguous = sum(1 for r in rows if r["pred"] == "?")
    if ambiguous:
        print(f"ambiguous replies (pred='?'): {ambiguous} ({ambiguous / len(rows):.2%})")

    order = [s["model"] for s in summary]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = list(range(len(summary)))
    for i, s in enumerate(summary):
        ax.plot([s["ci95_lo"], s["ci95_hi"]], [i, i], color="#6F7B87", lw=1.6, alpha=0.55, solid_capstyle="round")
        ax.scatter([s["accuracy"]], [i], s=46, color="#3B7EA1", edgecolor="white", linewidth=0.7, zorder=3)
        ax.text(1.012, i, f"{round(s['accuracy'], 4):.1%}", va="center", ha="left", fontsize=8, color="#333333", clip_on=False)
    ax.set_yticks(y, [short(s["model"]) for s in summary])
    ax.invert_yaxis()
    ax.set_xlim(0.78, 1.0)
    ax.set_xlabel("Accuracy (exact letter match), 95% Wilson intervals")
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"Zero-shot accuracy, n = {summary[0]['n']} questions per model")
    savefig(fig, outdir, "accuracy_by_model")

    vals = [
        [
            sum(acc_module.get((m, mod), [0])) / len(acc_module.get((m, mod), [0]))
            if (m, mod) in acc_module
            else float("nan")
            for mod in modules
        ]
        for m in order
    ]
    vals_t = [list(col) for col in zip(*vals)]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_teal", ["#F7F9F8", "#CFE3DF", "#7FB3A8", "#3E7C74", "#1F4E57"])
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    im = ax.imshow(vals_t, cmap=cmap, vmin=0.55, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(order)), [short(m) for m in order], rotation=42, ha="right", fontsize=8)
    ax.set_yticks(range(len(modules)), [mod_label(m) for m in modules], fontsize=8.2)
    for i in range(len(modules)):
        for j in range(len(order)):
            v = vals_t[i][j]
            if not math.isnan(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.2, color="white" if v >= 0.86 else "#2A3A3A")
    ax.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(modules))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3, linestyle="-")
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    n_cathsap = sum(1 for m in modules if bank_of[m] == "cathsap")
    ax.axhline(n_cathsap - 0.5, color="#222222", lw=1.3)
    ax.text(len(order) - 0.16, (n_cathsap - 1) / 2, "CATHSAP", rotation=90, va="center", ha="center", fontsize=7, color="#777777")
    ax.text(
        len(order) - 0.16,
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
    ax.set_title("Accuracy by module and model")
    savefig(fig, outdir, "model_by_module")

    print(f"\nwrote outputs/mcq_summary.csv and figures to {outdir}/")


if __name__ == "__main__":
    main()
