"""Cost per correct answer, strategy by strategy, from the text on disk.

Every prompt is rebuilt from the question bank and the result files, so this
makes no API calls and takes nothing on trust from account totals. Token counts
are estimated at four characters per token; the one component that cannot be
read back is the reviewer reply, because only its extracted letter and a
truncated rationale were stored. Its length is therefore a constant calibrated
against the retrieval arm, the only arm with provider-reported spend (see
REVIEW_OUT_TOKENS).

Writes:
  outputs/cost_per_correct.csv   one row per strategy
  outputs/all_wrong_items.csv    the items every model missed, with each answer
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as cfgmod  # noqa: E402
import pricing as pr  # noqa: E402
import prompts  # noqa: E402
from pipeline import extract_letter  # noqa: E402
from voting import is_tied, is_unanimous, majority_letter

OUT = Path("outputs")

# Reviewer replies were stored as an extracted letter plus a rationale capped at
# 300 characters, so their true length is not on disk. At 120 tokens the
# reconstruction of the retrieval arm reproduces the $71.05 the provider billed
# for that arm, and the single-model leg of the same reconstruction lands within
# 2% of its share. Varying this by +/-30 tokens moves total council cost by
# about 4% and changes no ranking.
REVIEW_OUT_TOKENS = 120


def load_jsonl_ids(path):
    return {r["id"] for r in csv.DictReader(open(path, newline="", encoding="utf-8"))}


def load_pair(path, key_model="responder"):
    """(question id, model) -> row, keeping only successful calls."""
    out = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        try:
            if float(r.get("latency_total_s") or -1) < 0:
                continue
        except ValueError:
            continue
        out[(r["id"], r[key_model])] = r
    return out


def load_by_id(path):
    out = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        try:
            if float(r.get("latency_total_s") or -1) < 0:
                continue
        except ValueError:
            continue
        out[r["id"]] = r
    return out


cfg = cfgmod.load("config.yaml")
RESPONDERS = [e["model"] for e in cfgmod.get_responders(cfg)]
JUDGE = cfgmod.get_judge(cfg)["model"]
bank = {q["id"]: q for q in json.loads(Path("mcq.json").read_text(encoding="utf-8"))}

drafts = load_pair(f"{OUT}/mcq_graded_regraded.csv")
rag_drafts = load_pair(f"{OUT}/mcq_graded_ragfull.csv")
council = load_by_id(f"{OUT}/mcq_council.csv")
council_rag = load_by_id(f"{OUT}/mcq_council_ragfull.csv")
jev = load_by_id(f"{OUT}/mcq_jev.csv")

# Retrieval context is stored per question on the single-model arm and is the
# same text the reviewers saw on the council arm.
rag_ctx = {}
for (qid, _), r in rag_drafts.items():
    rag_ctx[qid] = r.get("context") or ""

# One fixed question set for every strategy, so accuracies and costs divide by
# the same denominator.
IDS = sorted(q for q in council if all((q, m) in drafts for m in RESPONDERS))
print(f"aligned questions: {len(IDS)}  models: {len(RESPONDERS)}")


# ---------------------------------------------------------------- call pricing
def draft_cost(qid, model, row, context=""):
    q = bank[qid]
    msgs = prompts.mcq_messages(q["question"], q["options"], context)
    return pr.cost(model, pr.message_tokens(msgs), pr.tok(row.get("reply") or ""))


def review_cost(qid, responder, draft_row, context=""):
    q = bank[qid]
    reviewer = cfgmod.get_reviewer_for(cfg, responder)["model"]
    msgs = prompts.reviewer_mcq_messages(
        q["question"], q["options"], draft_row.get("reply") or "", context
    )
    return pr.cost(reviewer, pr.message_tokens(msgs), REVIEW_OUT_TOKENS)


def judge_cost(qid, reviews, rationale=""):
    """One judge call. Its reply was stored as the rationale it returned."""
    q = bank[qid]
    msgs = prompts.judge_mcq_messages(q["question"], q["options"], reviews)
    return pr.cost(JUDGE, pr.message_tokens(msgs), pr.tok("Answer: X\nRationale: " + rationale))


def reviews_for(row):
    """The review block the judge actually read, for costing its prompt."""
    return json.loads(row["reviews"])


def raw_reviews_for(qid, src=None):
    """The control judge's input: each draft's letter and its first 300 chars."""
    src = src if src is not None else drafts
    return [
        {"letter": src[(qid, m)].get("pred") or "?", "rationale": (src[(qid, m)].get("reply") or "")[:300]}
        for m in RESPONDERS
    ]


# -------------------------------------------------------------------- outcomes
draft_ok = {q: {m: int(drafts[(q, m)]["correct"]) for m in RESPONDERS} for q in IDS}
letters = {q: {m: drafts[(q, m)]["pred"] for m in RESPONDERS} for q in IDS}
answer = {q: council[q]["answer"] for q in IDS}

majority_pred, majority_ok, ties = {}, 0, 0
unanimous = []
for q in IDS:
    votes = [letters[q][m] for m in RESPONDERS]
    if is_tied(votes):
        ties += 1
    majority_pred[q] = majority_letter(votes)
    majority_ok += int(majority_pred[q] == answer[q])
    if is_unanimous(votes):
        unanimous.append(q)
disputed = [q for q in IDS if q not in set(unanimous)]
DISPUTED = set(disputed)

best = max(RESPONDERS, key=lambda m: sum(draft_ok[q][m] for q in IDS))
print(f"best single model: {pr.short(best)}  unanimous: {len(unanimous)}  disputed: {len(disputed)}  ties: {ties}")


def council_extra_cost(qid, rag=False):
    """Everything the council adds on top of the drafts: eight reviews and a judge."""
    ctx = rag_ctx.get(qid, "") if rag else ""
    src = rag_drafts if rag else drafts
    total = sum(review_cost(qid, m, src[(qid, m)], ctx) for m in RESPONDERS)
    row = council_rag[qid] if rag else council[qid]
    return total + judge_cost(qid, reviews_for(row), row.get("judge_rationale") or "")


def council_cost(qid, rag=False):
    """The full price of answering one item this way, drafts included."""
    src = rag_drafts if rag else drafts
    ctx = rag_ctx.get(qid, "") if rag else ""
    return sum(draft_cost(qid, m, src[(qid, m)], ctx) for m in RESPONDERS) + council_extra_cost(qid, rag)


def judge_only_cost(qid):
    total = sum(draft_cost(qid, m, drafts[(qid, m)]) for m in RESPONDERS)
    return total + judge_cost(qid, raw_reviews_for(qid), council[q].get("judge_rationale") or "")


def majority_cost(qid):
    return sum(draft_cost(qid, m, drafts[(qid, m)]) for m in RESPONDERS)


def single_cost(qid, model, rag=False):
    src = rag_drafts if rag else drafts
    return draft_cost(qid, model, src[(qid, model)], rag_ctx.get(qid, "") if rag else "")


# -------------------------------------------------------------------- strategy
def summarise(name, basis, cost_of, ok_of, calls_of):
    total = sum(cost_of(q) for q in IDS)
    ok = sum(ok_of(q) for q in IDS)
    n = len(IDS)
    return {
        "strategy": name,
        "basis": basis,
        "n_items": n,
        "calls": sum(calls_of(q) for q in IDS),
        "total_usd": round(total, 2),
        "usd_per_item": round(total / n, 7),
        "correct": ok,
        "accuracy": round(ok / n, 4),
        "usd_per_correct": round(total / ok, 7) if ok else "",
    }


rows = []

rows.append(
    summarise(
        "jev-1.14",
        "run",
        lambda q: float(jev[q]["cost"]),
        lambda q: int(jev[q]["correct"]),
        lambda q: 1,
    )
)

for m in RESPONDERS:
    rows.append(
        summarise(
            f"single:{pr.short(m)}",
            "run",
            lambda q, m=m: single_cost(q, m),
            lambda q, m=m: draft_ok[q][m],
            lambda q: 1,
        )
    )

rows.append(
    summarise(
        "majority vote (8)",
        "run",
        majority_cost,
        lambda q: int(majority_pred[q] == answer[q]),
        lambda q: len(RESPONDERS),
    )
)

rows.append(
    summarise(
        "judge only (8 drafts, 1 judge)",
        "run",
        judge_only_cost,
        lambda q: int(council[q]["judge_raw_correct"]),
        lambda q: len(RESPONDERS) + 1,
    )
)

rows.append(
    summarise(
        "council (8 drafts, 8 reviews, 1 judge)",
        "run",
        council_cost,
        lambda q: int(council[q]["judge_correct"]),
        lambda q: 2 * len(RESPONDERS) + 1,
    )
)

# Routing: pay for reviewers and the judge only where the panel disagrees.
# Majority is free once the drafts exist, so unanimous items stop there. The
# disputed-item accuracy is the observed council result on those items; this is
# arithmetic on two measured arms, not a separate run.
def routed_cost(q):
    base = majority_cost(q)
    if q in DISPUTED:
        base += sum(review_cost(q, m, drafts[(q, m)]) for m in RESPONDERS)
        base += judge_cost(q, reviews_for(council[q]), council[q].get("judge_rationale") or "")
    return base


def routed_ok(q):
    return int(majority_pred[q] == answer[q]) if q not in DISPUTED else int(council[q]["judge_correct"])


rows.append(
    summarise(
        "routed: majority, council on disputes",
        "simulated",
        routed_cost,
        routed_ok,
        lambda q: len(RESPONDERS) + (len(RESPONDERS) + 1 if q in DISPUTED else 0),
    )
)

# Retrieval arm, on the questions it also answered.
rag_ids = [q for q in IDS if q in council_rag and all((q, m) in rag_drafts for m in RESPONDERS)]
print(f"aligned questions with retrieval: {len(rag_ids)}")


def summarise_rag(name, cost_of, ok_of, calls_of):
    total = sum(cost_of(q) for q in rag_ids)
    ok = sum(ok_of(q) for q in rag_ids)
    n = len(rag_ids)
    return {
        "strategy": name,
        "basis": "run",
        "n_items": n,
        "calls": sum(calls_of(q) for q in rag_ids),
        "total_usd": round(total, 2),
        "usd_per_item": round(total / n, 7),
        "correct": ok,
        "accuracy": round(ok / n, 4),
        "usd_per_correct": round(total / ok, 7) if ok else "",
    }


rows.append(
    summarise_rag(
        f"single + retrieval:{pr.short(best)}",
        lambda q: single_cost(q, best, rag=True),
        lambda q: int(rag_drafts[(q, best)]["correct"]),
        lambda q: 1,
    )
)
rows.append(
    summarise_rag(
        "council + retrieval",
        lambda q: council_cost(q, rag=True),
        lambda q: int(council_rag[q]["judge_correct"]),
        lambda q: 2 * len(RESPONDERS) + 1,
    )
)

# Every point, for the cost-versus-accuracy figure. Same arithmetic as above,
# one row per model rather than per strategy.
points = [
    {
        "label": "Jev 1.14 (decision model)",
        "family": "jev",
        "accuracy": round(sum(int(jev[q]["correct"]) for q in IDS) / len(IDS), 4),
        "usd_per_correct": round(sum(float(jev[q]["cost"]) for q in IDS) / max(1, sum(int(jev[q]["correct"]) for q in IDS)), 7),
    }
]
for m in RESPONDERS:
    ok = sum(draft_ok[q][m] for q in IDS)
    c = sum(single_cost(q, m) for q in IDS)
    points.append(
        {"label": f"{pr.short(m)}", "family": "single", "accuracy": round(ok / len(IDS), 4),
         "usd_per_correct": round(c / ok, 7) if ok else ""}
    )
    okr = sum(int(rag_drafts[(q, m)]["correct"]) for q in rag_ids)
    cr = sum(single_cost(q, m, rag=True) for q in rag_ids)
    points.append(
        {"label": f"{pr.short(m)} + retrieval", "family": "single_rag", "accuracy": round(okr / len(rag_ids), 4),
         "usd_per_correct": round(cr / okr, 7) if okr else ""}
    )
for r in rows:
    if r["strategy"].startswith("single") or r["strategy"].startswith("jev"):
        continue
    points.append(
        {"label": r["strategy"], "family": "pooled", "accuracy": r["accuracy"], "usd_per_correct": r["usd_per_correct"]}
    )

with open(f"{OUT}/cost_points.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["label", "family", "accuracy", "usd_per_correct"])
    w.writeheader()
    w.writerows(points)

# ---------------------------------------------------------------------- output
cols = ["strategy", "basis", "n_items", "calls", "total_usd", "usd_per_item", "correct", "accuracy", "usd_per_correct"]
with open(f"{OUT}/cost_per_correct.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

# ------------------------------------------------------------- cost by bank
# The abstract compares accuracy and cost between the two banks. Same
# arithmetic as the single-model rows above, split by the council file's bank
# label. Only the eight LLMs: Jev is billed separately and is not a candidate.
bank_cost = {}
for q in IDS:
    b = council[q]["bank"]
    a = bank_cost.setdefault(b, {"items": 0, "usd": 0.0, "ok": 0, "calls": 0})
    a["items"] += 1
    a["ok"] += sum(draft_ok[q][m] for m in RESPONDERS)
    a["calls"] += len(RESPONDERS)
    a["usd"] += sum(single_cost(q, m) for m in RESPONDERS)

with open(f"{OUT}/cost_by_bank.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(
        f, fieldnames=["bank", "items", "llm_answers", "usd_total", "correct", "usd_per_correct"]
    )
    w.writeheader()
    for b, a in sorted(bank_cost.items()):
        w.writerow(
            {
                "bank": b,
                "items": a["items"],
                "llm_answers": a["calls"],
                "usd_total": round(a["usd"], 4),
                "correct": a["ok"],
                "usd_per_correct": round(a["usd"] / a["ok"], 7),
            }
        )

print("\ncost per correct answer by bank (eight LLMs, baselines):")
for b, a in sorted(bank_cost.items()):
    print(
        f"  {b:8s} {a['items']:4d} items  ${a['usd']:5.2f}  "
        f"{a['ok']:5d}/{a['calls']:5d} correct  ${a['usd'] / a['ok']:.6f} per correct"
    )

# Per-model, per-bank cost, so the claim that the bank cost difference changes
# direction across models is reproducible rather than asserted.
model_bank = []
for m in RESPONDERS:
    for b in ("accsap", "cathsap"):
        qs = [q for q in IDS if council[q]["bank"] == b]
        ok = sum(draft_ok[q][m] for q in qs)
        usd = sum(single_cost(q, m) for q in qs)
        model_bank.append(
            {
                "model": pr.short(m),
                "bank": b,
                "items": len(qs),
                "correct": ok,
                "usd_total": round(usd, 6),
                "usd_per_correct": round(usd / ok, 8) if ok else "",
            }
        )

with open(f"{OUT}/cost_by_model_bank.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(
        f,
        fieldnames=["model", "bank", "items", "correct", "usd_total", "usd_per_correct"],
    )
    w.writeheader()
    w.writerows(model_bank)

print("\nper-model cost per correct answer, ACCSAP vs CATHSAP:")
for m in RESPONDERS:
    a = next(r for r in model_bank if r["model"] == pr.short(m) and r["bank"] == "accsap")
    c = next(r for r in model_bank if r["model"] == pr.short(m) and r["bank"] == "cathsap")
    print(
        f"  {pr.short(m):24s} ${a['usd_per_correct']:.6f}  ${c['usd_per_correct']:.6f}  "
        f"{'lower on CATHSAP' if c['usd_per_correct'] < a['usd_per_correct'] else 'higher on CATHSAP'}"
    )

print(
    f"\n{'strategy':46s} {'n':>4s} {'calls':>6s} {'total':>9s} {'/item':>9s} {'acc':>7s} {'/correct':>9s}"
)
for r in rows:
    print(
        f"{r['strategy']:46s} {r['n_items']:4d} {r['calls']:6d} {r['total_usd']:9.2f} "
        f"{r['usd_per_item']:9.4f} {r['accuracy']:7.1%} {r['usd_per_correct']:9.4f}"
    )

# ------------------------------------------------------- reconciliation check
# The retrieval arm is the only one with provider-reported spend: $71.05, of
# which $24.03 was the draft calls and $47.02 the reviewers plus both judge
# passes. Rebuild the same call list here and compare.
print("\nreconciliation of the retrieval arm against provider-reported spend:")
rec_drafts = sum(
    draft_cost(q, m, rag_drafts[(q, m)], rag_ctx.get(q, "")) for q in rag_ids for m in RESPONDERS
)
rec_extra = 0.0
for q in rag_ids:
    rec_extra += council_extra_cost(q, rag=True)
    # the control judge pass was paid for as well, but is not a deployment cost
    rec_extra += judge_cost(q, raw_reviews_for(q, rag_drafts), council_rag[q].get("judge_rationale") or "")
print(f"  draft calls         ${rec_drafts:7.2f}   reported $24.03  ({rec_drafts / 24.03 - 1:+.1%})")
print(f"  reviews + 2 judges  ${rec_extra:7.2f}   reported $47.02  ({rec_extra / 47.02 - 1:+.1%})")
print(
    f"  arm total           ${rec_drafts + rec_extra:7.2f}   reported $71.05  "
    f"({(rec_drafts + rec_extra) / 71.05 - 1:+.1%})"
)
# ------------------------------------------------------------ all-wrong items
all_wrong = [q for q in IDS if sum(draft_ok[q].values()) == 0]
print(f"\nitems every model missed: {len(all_wrong)}")

acols = (
    ["id", "bank", "module", "question", "answer", "unanimous_error", "models_right_after_retrieval"]
    + [f"base:{pr.short(m)}" for m in RESPONDERS]
    + ["base:council", "base:council_correct"]
    + [f"rag:{pr.short(m)}" for m in RESPONDERS]
    + ["rag:council", "rag:council_correct"]
)
rows_wrong = []
for q in all_wrong:
    n_right_rag = sum(1 for m in RESPONDERS if (q, m) in rag_drafts and rag_drafts[(q, m)]["correct"] == "1")
    r = {
        "id": q,
        "bank": council[q]["bank"],
        "module": council[q]["module"],
        "question": bank[q]["question"],
        "answer": answer[q],
        "unanimous_error": int(len({letters[q][m] for m in RESPONDERS}) == 1),
        "models_right_after_retrieval": n_right_rag,
        "base:council": council[q]["judge_pred"],
        "base:council_correct": council[q]["judge_correct"],
        "rag:council": council_rag[q]["judge_pred"] if q in council_rag else "",
        "rag:council_correct": council_rag[q]["judge_correct"] if q in council_rag else "",
    }
    for m in RESPONDERS:
        r[f"base:{pr.short(m)}"] = drafts[(q, m)]["pred"]
        r[f"rag:{pr.short(m)}"] = rag_drafts[(q, m)]["pred"] if (q, m) in rag_drafts else ""
    rows_wrong.append(r)

with open(f"{OUT}/all_wrong_items.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=acols)
    w.writeheader()
    w.writerows(rows_wrong)

n_unan = sum(r["unanimous_error"] for r in rows_wrong)
fixed_any = sum(1 for r in rows_wrong if r["models_right_after_retrieval"] > 0)
fixed_council = sum(1 for r in rows_wrong if r["rag:council_correct"] == "1")
fixed_base = sum(1 for r in rows_wrong if r["base:council_correct"] == "1")
print(f"  {n_unan} are unanimous errors, {len(all_wrong) - n_unan} split the panel")
print(f"  baseline council recovered {fixed_base}")
print(f"  with retrieval: any single model recovered {fixed_any}; the council recovered {fixed_council}")
print(f"\nwrote {OUT}/cost_per_correct.csv and {OUT}/all_wrong_items.csv")
