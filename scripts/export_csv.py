"""Turn the raw run records into tidy CSVs for analysis.

The pipeline stores everything in outputs/<tag>/responses.jsonl, one JSON line
per call, appended as each call finishes (including failed attempts and calls
that were later retried). This script reduces that to one row per (model,
question): the answer that counts, or, if the call never succeeded, its last
error.

Writes:
  outputs/<tag>/results.csv   one row per (model, question) for that run
  outputs/results_all.csv     all runs stacked, with a `tag` column

Long text (the reply, the reasoning, retrieved passages) stays in the JSONL;
the CSV keeps the fields analysis needs. No API calls.

  python scripts/export_csv.py                 every run under outputs/
  python scripts/export_csv.py run1 run2 rag   only these
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import load_records  # noqa: E402

COLUMNS = [
    "tag", "id", "bank", "module", "has_figure", "n_figures",
    "model", "vendor", "host_requested", "provider", "model_returned",
    "status", "answer", "pred", "correct", "parse", "truncated", "finish_reason",
    "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "cost",
    "wall_s", "total_s", "or_latency_ms", "or_generation_time_ms",
    "attempts", "n_failed_attempts", "error",
    "reasoning_effort", "max_tokens", "per_model_concurrency", "rag", "n_passages", "passage_sources",
    "started_at", "finished_at", "generation_id",
]


def final_records(records):
    """The record that counts for each (model, question): the last success, else the last error."""
    best = {}
    for r in records:
        k = (r["model"], r["id"])
        if "error" not in r or k not in best or "error" in best[k]:
            best[k] = r
    return list(best.values())


def to_row(r):
    ok = "error" not in r
    sources = r.get("context_sources") or []
    return {
        **{c: r.get(c) for c in COLUMNS},
        "vendor": r["model"].split("/")[0],
        "status": "answered" if ok else "failed",
        "correct": r.get("correct") if ok else None,
        "n_failed_attempts": len(r.get("attempt_errors") or []),
        "error": (r.get("error") or "")[:500] or None,
        "n_passages": len(sources) or None,
        "passage_sources": "; ".join(str(s.get("source")) for s in sources) or None,
        "per_model_concurrency": r.get("per_model_concurrency", r.get("concurrency")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tags", nargs="*", help="run tags (default: every folder under outputs/ with responses)")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    tags = args.tags or sorted(p.parent.name for p in out.glob("*/responses.jsonl"))
    frames = []
    for tag in tags:
        path = out / tag / "responses.jsonl"
        if not path.exists():
            print(f"{tag}: no responses.jsonl, skipped")
            continue
        recs = load_records(path)
        df = pd.DataFrame([to_row(r) for r in final_records(recs)], columns=COLUMNS)
        df = df.sort_values(["model", "id"]).convert_dtypes()   # whole numbers stay whole, blanks stay blank
        df.to_csv(out / tag / "results.csv", index=False)
        frames.append(df)
        n_fail = (df["status"] == "failed").sum()
        print(f"{tag}: {len(recs)} records -> {len(df)} rows "
              f"({df['model'].nunique()} models x {df['id'].nunique()} questions; {n_fail} failed) "
              f"-> {out / tag / 'results.csv'}")
    if frames:
        allf = pd.concat(frames, ignore_index=True)
        allf.to_csv(out / "results_all.csv", index=False)
        print(f"all: {len(allf)} rows -> {out / 'results_all.csv'}")


if __name__ == "__main__":
    main()
