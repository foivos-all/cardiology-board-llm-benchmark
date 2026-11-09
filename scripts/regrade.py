"""Recompute `pred`/`correct` for a graded run from the stored replies.

Why this exists: `outputs/mcq_graded.csv` was written across several days, and the
answer parser changed in between. The original parser

    re.search(r"\\b([A-E])\\b", text.upper())

returns the first standalone capital letter anywhere in the reply, which in
cardiology prose is usually the "A" of "ACC/AHA". Two models (sonnet, flash-lite)
were graded entirely under that parser; the other six were graded after the fix.
Comparing the two halves of one baseline against an external run is therefore
invalid, which is what this script repairs.

Regrading is deterministic and free: it reuses `extract_letter` from the live
pipeline, so every row of every arm ends up scored by identical code. The input
file is never modified; the output is a new file.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline import extract_letter  # noqa: E402


def load(path):
    """Latest successful row per (id, responder), in file order."""
    latest = {}
    dupes = Counter()
    order = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                if float(r.get("latency_total_s") or -1) < 0:
                    continue
            except ValueError:
                continue
            key = (r["id"], r["responder"])
            if key in latest:
                dupes[r["responder"]] += 1
            else:
                order.append(key)
            latest[key] = r
    return latest, order, dupes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="outputs/mcq_graded.csv")
    ap.add_argument("--out", dest="out", default="outputs/mcq_graded_regraded.csv")
    args = ap.parse_args()

    rows, order, dupes = load(args.inp)
    print(f"{args.inp}: {len(rows)} successful rows, {sum(dupes.values())} duplicate rows dropped")
    if dupes:
        for m, n in dupes.most_common():
            print(f"  {m.rsplit('/', 1)[-1]:24s} {n} duplicate rows")

    stats = defaultdict(lambda: {"n": 0, "old": 0, "new": 0, "changed": 0})
    changed_examples = []
    for key in order:
        r = rows[key]
        m = r["responder"]
        ans = r["answer"]
        old = (r.get("pred") or "?").strip().upper()[:1] or "?"
        new = extract_letter(r.get("reply") or "")
        s = stats[m]
        s["n"] += 1
        s["old"] += int(old == ans)
        s["new"] += int(new == ans)
        if old != new:
            s["changed"] += 1
            if len(changed_examples) < 5:
                changed_examples.append((r["id"], m, ans, old, new))
        r["pred_original"] = old
        r["pred"] = new
        r["correct"] = int(new == ans)

    fields = list(next(iter(rows.values())).keys())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key in order:
            w.writerow(rows[key])

    print(f"\n{'model':24s} {'n':>4s} {'stored':>8s} {'regraded':>9s} {'delta':>7s} {'preds changed':>14s}")
    tn = to = tr = 0
    for m in sorted(stats, key=lambda x: -stats[x]["n"]):
        s = stats[m]
        tn += s["n"]
        to += s["old"]
        tr += s["new"]
        print(
            f"{m.rsplit('/', 1)[-1]:24s} {s['n']:4d} {100*s['old']/s['n']:7.1f}% "
            f"{100*s['new']/s['n']:8.1f}% {100*(s['new']-s['old'])/s['n']:+7.1f} "
            f"{s['changed']:6d} ({100*s['changed']/s['n']:4.1f}%)"
        )
    print(
        f"{'POOLED':24s} {tn:4d} {100*to/tn:7.1f}% {100*tr/tn:8.1f}% "
        f"{100*(tr-to)/tn:+7.1f} {sum(s['changed'] for s in stats.values()):6d}"
    )
    if changed_examples:
        print("\nexamples where the stored pred disagreed with the reply:")
        for qid, m, ans, old, new in changed_examples:
            print(f"  {qid:22s} {m.rsplit('/',1)[-1]:22s} key={ans} stored={old} regraded={new}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
