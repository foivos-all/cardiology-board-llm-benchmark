"""Attribute RAG spend from the text actually stored in the result files.

OpenRouter reports account-wide usage only, so this reconstructs per-call cost
from the prompt and response text held in the CSVs. Token counts are estimated
at 4 characters per token, which is close for English prose; treat the total as
+/- 15%.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as cfgmod  # noqa: E402

PRICES = {
    "anthropic/claude-opus-5.5": (4.0, 20.0),
    "anthropic/claude-sonnet-5.5": (2.0, 10.0),
    "anthropic/claude-haiku-5.5": (0.1, 0.5),
    "openai/gpt-6.1-sol": (2.0, 10.0),
    "openai/gpt-6.1-terra": (1.0, 5.0),
    "openai/gpt-6-luna": (0.1, 0.5),
    "google/gemini-3.8-flash": (0.825, 4.125),
    "google/gemini-3.5-flash-lite": (0.3, 2.5),
    "x-ai/grok-4.7": (2.0, 6.0),
}


def tok(text):
    return max(1, round(len(text) / 4))


def cost(model, tin, tout):
    model = model.removeprefix("openrouter/")
    pin, pout = PRICES[model]
    return tin / 1e6 * pin + tout / 1e6 * pout


cfg = cfgmod.load("config.yaml")
responders = cfgmod.get_responders(cfg)
judge = cfgmod.get_judge(cfg)["model"]
bank = {q["id"]: q for q in json.loads(Path("mcq.json").read_text(encoding="utf-8"))}


def ok(r):
    try:
        return float(r.get("latency_total_s") or -1) >= 0
    except ValueError:
        return False


def opts(qid):
    o = bank.get(qid, {}).get("options") or {}
    return " ".join(f"{k}{v}" for k, v in sorted(o.items()))


def graded(path):
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        if ok(r):
            yield r


# ---------- MCQ arm ----------
mcq = defaultdict(lambda: [0, 0, 0.0, 0])
for r in graded("outputs/mcq_graded_ragfull.csv"):
    m = r["responder"]
    tin = tok(bank[r["id"]]["question"] + " " + opts(r["id"]) + " " + (r.get("context") or ""))
    tout = tok(r.get("reply") or "")
    mcq[m][0] += 1
    mcq[m][1] += tin
    mcq[m][2] += cost(m, tin, tout)
    mcq[m][3] += tout

print("MCQ RAG arm (complete)")
print(f"{'model':26s} {'calls':>6s} {'prompt tok':>11s} {'out tok':>8s} {'cost':>8s}")
mcq_total = 0.0
for m, (n, tin, c, tout) in sorted(mcq.items()):
    mcq_total += c
    print(f"{m.rsplit('/',1)[-1]:26s} {n:6d} {tin//n:11d} {tout//n:8d} ${c:7.2f}")
print(f"{'TOTAL':26s} {sum(v[0] for v in mcq.values()):6d} {'':11s} {'':8s} ${mcq_total:7.2f}")

# ---------- council arm ----------
ctx = {}
drafts = {}
for r in graded("outputs/mcq_graded_ragfull.csv"):
    ctx[r["id"]] = r.get("context") or ""
    drafts[(r["id"], r["responder"])] = r.get("reply") or ""

rows = list(graded("outputs/mcq_council_ragfull.csv"))
rev_cost = 0.0
jud_cost = 0.0
rev_calls = 0
for r in rows:
    qid = r["id"]
    qtext = bank[qid]["question"] + " " + opts(qid)
    context = ctx.get(qid, "")
    revised = json.loads(r.get("revised") or "{}")
    # one reviewer call per responder that produced a draft
    for e in responders:
        name = e["model"]
        if name.rsplit("/", 1)[-1] not in revised:
            continue
        draft = drafts.get((qid, name), "")
        rmodel = cfgmod.get_reviewer_for(cfg, name)["model"]
        tin = tok(qtext + " " + draft + " " + context)
        rev_cost += cost(rmodel, tin, 150)
        rev_calls += 1
    # two judge passes: revised reviews, then raw drafts
    reviews = qtext + " " + " ".join(f"{k}: 300 chars of rationale " for k in revised)
    jud_cost += cost(judge, tok(reviews), 80) * 2

n = len(rows)
print(f"\nCouncil RAG arm ({n}/828 items done)")
print(f"  reviewer calls {rev_calls:5d}   ${rev_cost:7.2f}")
print(f"  judge calls    {2*n:5d}   ${jud_cost:7.2f}")
council_total = rev_cost + jud_cost
print(f"  subtotal                ${council_total:7.2f}")
if n:
    proj = council_total * 828 / n
    print(f"  projected at 828 items  ${proj:7.2f}")

print(f"\nRAG SPEND SO FAR (MCQ + council to date)  ${mcq_total + council_total:7.2f}")
print(f"projected RAG total when finished         ${mcq_total + council_total * 828 / max(n,1):7.2f}")
