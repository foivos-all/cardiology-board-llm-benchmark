"""Compare a RAG run against the no-RAG baseline on the same items.

Two arms are compared when present:

  MCQ     per (item, model) pairing of `correct`
  council per item pairing of `judge_correct`

Everything is paired, so the exact McNemar test is the right one. Pools across
models are descriptive only: the same questions repeat, so the units are not
independent.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from council_analysis import mcnemar_exact  # noqa: E402
from pipeline import extract_letter  # noqa: E402


def load_graded(path):
    """Latest successful row per (id, responder), with a parser-consistency check.

    `pred` is a stored artifact of whatever `extract_letter` looked like when the
    row was written. If a file was produced across a parser change, its stored
    labels are not comparable to a later run, so warn loudly instead of silently
    mixing scoring rules.
    """
    latest = {}
    stale = 0
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        try:
            if float(r.get("latency_total_s") or -1) < 0:
                continue
        except ValueError:
            continue
        latest[(r["id"], r["responder"])] = r
        if (r.get("pred") or "?").strip().upper()[:1] != extract_letter(r.get("reply") or ""):
            stale += 1
    if stale:
        print(
            f"WARNING {path}: {stale}/{len(latest)} stored preds disagree with the current parser. "
            f"Run scripts/regrade.py and compare against the regraded file."
        )
    return latest


def load_items(path, key="id"):
    out = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        try:
            if float(r.get("latency_total_s") or -1) < 0:
                continue
        except ValueError:
            continue
        out[r["id"]] = r
    return out


def summarize(pairs):
    n = len(pairs)
    base = sum(b for b, _ in pairs)
    rag = sum(r for _, r in pairs)
    b = sum(1 for x, y in pairs if x and not y)  # baseline right, RAG wrong
    c = sum(1 for x, y in pairs if not x and y)  # baseline wrong, RAG right
    return {
        "n": n,
        "baseline_correct": base,
        "baseline_acc": 100.0 * base / n if n else float("nan"),
        "rag_correct": rag,
        "rag_acc": 100.0 * rag / n if n else float("nan"),
        "delta": (100.0 * (rag - base) / n) if n else float("nan"),
        "fixed": c,
        "broken": b,
        "net": c - b,
        "p": mcnemar_exact(b, c),
    }


def line(label, s, width=30):
    return (
        f"{label[:width]:{width}s} {s['n']:5d} {s['baseline_acc']:6.1f}% {s['rag_acc']:6.1f}% "
        f"{s['delta']:+6.1f} {s['fixed']:6d} {s['broken']:6d} {s['p']:7.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="outputs/mcq_graded_regraded.csv",
                    help="regraded baseline; the raw file mixes two answer parsers")
    ap.add_argument("--rag", default="outputs/mcq_graded_ragfull.csv")
    ap.add_argument("--council-baseline", default="outputs/mcq_council.csv")
    ap.add_argument("--council-rag", default="outputs/mcq_council_ragfull.csv")
    ap.add_argument("--bank", default="mcq.json", help="for module labels")
    ap.add_argument("--out-md", default="outputs/rag_full.md")
    ap.add_argument("--out-csv", default="outputs/rag_full_comparison.csv")
    args = ap.parse_args()

    rows = []
    md = []

    if Path(args.rag).exists():
        base = load_graded(args.baseline)
        rag = load_graded(args.rag)
        models = sorted({m for _, m in rag})
        paired = defaultdict(dict)
        for (qid, model), r in rag.items():
            if (qid, model) in base:
                paired[model][qid] = (int(base[(qid, model)]["correct"]) == 1, int(r["correct"]) == 1)

        print("MCQ arm (paired by item and model)")
        print(f"{'model':30s} {'n':>5s} {'base':>7s} {'rag':>7s} {'delta':>6s} {'fixed':>6s} {'broke':>6s} {'p':>7s}")
        md += ["## MCQ arm", "", "| model | n | baseline | RAG | delta | fixed | broken | p |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m in models:
            if not paired[m]:
                continue
            s = summarize([paired[m][q] for q in sorted(paired[m])])
            print(line(m.rsplit("/", 1)[-1], s))
            md.append(
                f"| {m.rsplit('/', 1)[-1]} | {s['n']} | {s['baseline_acc']:.1f}% | {s['rag_acc']:.1f}% | "
                f"{s['delta']:+.1f} | {s['fixed']} | {s['broken']} | {s['p']:.3f} |"
            )
            rows.append({"arm": "mcq", "scope": "model", "key": m, **s})

        pooled = summarize([paired[m][q] for m in models for q in sorted(paired[m])])
        print(line("pooled model-item pairs", pooled, 30) + "  (descriptive)")
        rows.append({"arm": "mcq", "scope": "pooled", "key": "all", **pooled})

        # module breakdown
        mod = {}
        try:
            import json

            for q in json.loads(Path(args.bank).read_text(encoding="utf-8")):
                mod[q["id"]] = q.get("module", "")
        except Exception:
            pass
        by_mod = defaultdict(list)
        for m in models:
            for q in sorted(paired[m]):
                by_mod[mod.get(q, "?")].append(paired[m][q])
        md += ["", "## By module", "", "| module | n | baseline | RAG | delta | fixed | broken | p |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        print("\nby module (pooled across models)")
        for name, pairs in sorted(by_mod.items(), key=lambda kv: -len(kv[1])):
            s = summarize(pairs)
            print(f"{name[:44]:44s} {s['n']:4d} {s['baseline_acc']:6.1f}% -> {s['rag_acc']:6.1f}% ({s['delta']:+5.1f})")
            md.append(
                f"| {name} | {s['n']} | {s['baseline_acc']:.1f}% | {s['rag_acc']:.1f}% | {s['delta']:+.1f} | "
                f"{s['fixed']} | {s['broken']} | {s['p']:.3f} |"
            )
            rows.append({"arm": "mcq", "scope": "module", "key": name, **s})
    else:
        print(f"no MCQ RAG run at {args.rag}; skipping MCQ arm")

    if Path(args.council_rag).exists() and Path(args.council_baseline).exists():
        cb = load_items(args.council_baseline)
        cr = load_items(args.council_rag)
        pairs = [
            (int(cb[q]["judge_correct"]) == 1, int(cr[q]["judge_correct"]) == 1)
            for q in sorted(cr)
            if q in cb
        ]
        s = summarize(pairs)
        print("\nCouncil arm (paired by item, judge decision)")
        print(line("council", s, 12))
        md += [
            "",
            "## Council arm",
            "",
            f"n={s['n']}  baseline {s['baseline_acc']:.1f}%  RAG {s['rag_acc']:.1f}%  "
            f"delta {s['delta']:+.1f}  fixed {s['fixed']}  broken {s['broken']}  p={s['p']:.3f}",
        ]
        rows.append({"arm": "council", "scope": "pooled", "key": "all", **s})
    else:
        print(f"no council pair at {args.council_rag}; skipping council arm")

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        fields = ["arm", "scope", "key", "n", "baseline_correct", "baseline_acc", "rag_correct", "rag_acc", "delta", "fixed", "broken", "net", "p"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    header = [
        "# RAG vs no-RAG",
        "",
        "Paired comparison. fixed = baseline wrong and RAG right; broken = baseline right and RAG wrong; "
        "p is an exact McNemar test. Pools across models are descriptive, since the same items repeat.",
        "",
    ]
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(header + md) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out_md} and {args.out_csv}")


if __name__ == "__main__":
    main()
