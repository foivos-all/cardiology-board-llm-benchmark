import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = range(len(summary))
    ax.barh(list(y), [s["accuracy"] for s in summary], color="#3b6fb6", zorder=3)
    ax.errorbar(
        [s["accuracy"] for s in summary],
        list(y),
        xerr=[
            [s["accuracy"] - s["ci95_lo"] for s in summary],
            [s["ci95_hi"] - s["accuracy"] for s in summary],
        ],
        fmt="none",
            ecolor="#222222",
        capsize=3,
        zorder=4,
    )
    ax.set_yticks(list(y), [short(s["model"]) for s in summary])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Accuracy (exact letter match)")
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.grid(axis="x", alpha=0.3, zorder=0)
    ax.set_title(f"Model accuracy on ACC/CATHSAP board questions (n={summary[0]['n']} per model)")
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
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(vals_t, cmap="RdYlGn", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(order)), [short(m) for m in order], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(modules)), [mod_label(m) for m in modules], fontsize=8)
    for i in range(len(modules)):
        for j in range(len(order)):
            v = vals_t[i][j]
            if not math.isnan(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6.5)
    n_cathsap = sum(1 for m in modules if bank_of[m] == "cathsap")
    ax.axhline(n_cathsap - 0.5, color="black", lw=1.2)
    fig.colorbar(im, ax=ax, label="accuracy", shrink=0.7)
    ax.set_title("Accuracy by module and model (top block: CATHSAP, bottom: ACCSAP)")
    savefig(fig, outdir, "model_by_module")

    print(f"\nwrote outputs/mcq_summary.csv and figures to {outdir}/")


if __name__ == "__main__":
    main()
