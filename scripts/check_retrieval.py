"""Inspect retrieval on real pilot items before committing to a paid run.

Prints the top-k retrieved chunks for a spread of pilot questions so the
retrieval step can be judged on actual content. The module-match column is a
rough heuristic, not a metric: several modules (miscellaneous, procedures)
have no single correct topic directory, so read the snippets.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as cfgmod  # noqa: E402
from pipeline import load_mcq  # noqa: E402
from retrieval import Retriever  # noqa: E402

# Rough map from question-bank module to the corpus topics expected to help.
EXPECTED = {
    "1. Arrhythmias": {"arrhythmia", "atrial_fibrillation", "ventricular_arrhythmia"},
    "2. Coronary Artery Disease": {"acs", "stemi", "chronic_coronary", "pci"},
    "3. Heart Failure & Cardiomyopathy": {"heart_failure", "cardiomyopathy", "cardiogenic_shock"},
    "4. Valvular disease": {"valvular", "aortic_stenosis", "mitral"},
    "5. Pericaridal Disease": {"pericardial"},
    "6. Congenital Heart Disease": {"congenital"},
    "7. Anatomy": {"anatomy"},
    "8. Pharmacology": {"pharmacology"},
    "9. Cardiac Imaging & Assessment": {"imaging"},
    "9. Pulmonary Circulation": {"pulmonary_hypertension"},
    "10. Systemic Disorders Affecting the Heart": {"systemic", "hypertension"},
    "8. Systemic Hypertension and Hypotension": {"hypertension"},
    "7. Vascular Diseases": {"vascular"},
    "1. Case Selection & Managment": {"acs", "pci", "chronic_coronary", "stemi", "valvular", "aortic_stenosis"},
    "2. Procedural Techniques I": {"pci", "bifurcation", "cto", "anatomy"},
    "3. Procedural Techniques II": {"bifurcation", "pci_complications", "cto", "pci"},
    "4. Complications": {"pci_complications", "cardiogenic_shock", "pci"},
    "5. Catheter-Based Management": {"pci", "cto", "bifurcation", "atrial_fibrillation", "arrhythmia"},
    "6. Basic science": {"basic_science"},
}


def topic_of(source):
    return source.split("/")[0] if source else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--pilot", default="outputs/pilot_ids.csv")
    ap.add_argument("--n", type=int, default=12, help="questions to inspect")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--data", default=None, help="data/mcq.csv path override")
    ap.add_argument("--no-prefix", action="store_true", help="disable the query instruction")
    ap.add_argument("--dense-only", action="store_true", help="disable BM25 fusion")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    rag = dict(cfg["rag"])
    if args.no_prefix:
        rag["query_prefix"] = ""
    if args.dense_only:
        rag["hybrid"] = False
    if args.data:
        cfg["run"]["mcq_path"] = args.data

    ret = Retriever(rag)
    questions = {q["id"]: q for q in load_mcq(cfg["run"]["mcq_path"])}
    pilot = list(csv.DictReader(open(args.pilot, newline="", encoding="utf-8")))

    # Spread the sample across strata and modules rather than taking the first n.
    buckets = defaultdict(list)
    for r in pilot:
        buckets[r["module"]].append(r)
    chosen = []
    while len(chosen) < args.n and any(buckets.values()):
        for mod in sorted(buckets):
            if buckets[mod] and len(chosen) < args.n:
                chosen.append(buckets[mod].pop(0))

    hits_by_module = Counter()
    total_by_module = Counter()
    print(f"prefix: {rag['query_prefix']!r}   model: {rag['embedding_model']}\n")

    for r in chosen:
        q = questions[r["id"]]
        hits = ret.retrieve(q["question"], top_k=args.top_k)
        expect = EXPECTED.get(q["module"], set())
        got = {topic_of(h["source"]) for h in hits}
        ok = bool(got & expect) if expect else None
        if expect:
            total_by_module[q["module"]] += 1
            hits_by_module[q["module"]] += int(ok)
        flag = "" if ok is None else ("  [TOPIC OK]" if ok else "  [topics " + ",".join(sorted(got)) + "]")
        print(f"[{r['stratum']}] {q['module']}{flag}")
        print(f"  Q: {q['question'][:130]}")
        print(f"  answer: {q['answer']}")
        for h in hits:
            print(f"   {h['score']:.3f}  {h['source']}  {h['text'][:110]}")

    expect_total = sum(total_by_module.values())
    expect_hit = sum(hits_by_module.values())
    if expect_total:
        print(f"\nmodule-topic match: {expect_hit}/{expect_total} questions had an expected topic in top-{args.top_k}")
        for mod in sorted(total_by_module):
            print(f"  {hits_by_module[mod]}/{total_by_module[mod]}  {mod}")
    ret.close()


if __name__ == "__main__":
    main()
