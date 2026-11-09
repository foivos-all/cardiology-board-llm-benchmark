"""Pick a stratified RAG pilot set from the completed zero-shot and council runs.

Random sampling is useless here: only 12 items are wrong for all eight models, and a
random 100 contains about 1.5 of them. This script takes every all-model-wrong item,
every contested item, and a fixed random sample of the unanimous remainder, so the
pilot actually has power to move the ceiling.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline import extract_letter


def load_drafts(path):
    latest = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0:
            latest[(r["id"], r["responder"])] = r
    drafts = defaultdict(dict)
    for (qid, model), r in latest.items():
        drafts[qid][model] = extract_letter(r.get("reply") or "")
    return drafts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graded", default="outputs/mcq_graded.csv")
    ap.add_argument("--council", default="outputs/mcq_council.csv")
    ap.add_argument("--out", default="outputs/pilot_ids.csv")
    ap.add_argument("--n-unanimous", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    drafts = load_drafts(args.graded)
    items = {}
    for r in csv.DictReader(open(args.council, newline="", encoding="utf-8")):
        if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0:
            items[r["id"]] = r

    rows = []
    for qid, r in items.items():
        letters = Counter(v for v in drafts.get(qid, {}).values() if v != "?")
        if not letters:
            continue
        distinct = set(letters)
        answer = r["answer"]
        rows.append(
            {
                "id": qid,
                "bank": r["bank"],
                "module": r["module"],
                "answer": answer,
                "n_models": sum(letters.values()),
                "n_distinct": len(distinct),
                "oracle_correct": int(answer in distinct),
            }
        )

    all_wrong = [r for r in rows if not r["oracle_correct"]]
    contested = [r for r in rows if r["n_distinct"] > 1]
    unanimous = [r for r in rows if r["n_distinct"] == 1]
    all_wrong_ids = {r["id"] for r in all_wrong}
    contested_ids = {r["id"] for r in contested}

    rng = random.Random(args.seed)
    pool = [r for r in unanimous if r["id"] not in all_wrong_ids]
    sample = rng.sample(pool, min(args.n_unanimous, len(pool)))

    chosen = {}
    for r in all_wrong:
        chosen[r["id"]] = dict(r, stratum="all_wrong" if r["n_distinct"] == 1 else "all_wrong_contested")
    for r in contested:
        chosen.setdefault(r["id"], dict(r, stratum="contested"))
    for r in sample:
        chosen.setdefault(r["id"], dict(r, stratum="unanimous_sample"))

    out = sorted(chosen.values(), key=lambda r: (r["bank"], r["module"], r["id"]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    Path(args.out).with_suffix(".txt").write_text("\n".join(r["id"] for r in out) + "\n", encoding="utf-8")

    by_stratum = Counter(r["stratum"] for r in out)
    by_module = Counter(r["module"] for r in out)
    print(f"bank: {len(rows)} items   all-wrong: {len(all_wrong)}   contested: {len(contested)}   unanimous: {len(unanimous)}")
    print(f"pilot: {len(out)} items -> {args.out}")
    for k, v in sorted(by_stratum.items()):
        print(f"  {k:22s} {v:4d}")
    print("modules:")
    for k, v in sorted(by_module.items()):
        print(f"  {k:40s} {v:4d}")
    print(f"\nid list: {Path(args.out).with_suffix('.txt')}")


if __name__ == "__main__":
    main()
