"""Ask every model every question, and record the answer, cost and time.

One call per (model, question). Each model is pinned to one host with no
fallback. Results are appended to outputs/<tag>/responses.jsonl as each call
finishes, so an interrupted run resumes without paying twice: a (model,
question) pair with a stored answer is skipped, one that only has an error is
tried again.

Per call it records the reply and the letter read from it, the key and whether
it matched, the host that actually answered, the tokens (including hidden
reasoning tokens) and the cost OpenRouter charged, and three timings:
our wall-clock time for the attempt that succeeded, and OpenRouter's time to
first token and generation time for the same call.

Usage:
  python src/pipeline.py --tag run1                  full run
  python src/pipeline.py --tag rag --rag             with retrieved passages
  python src/pipeline.py --tag pilot --sample 20     10 text + 10 figure questions
  python src/pipeline.py --tag run1 --dry-run        show what would be sent; no calls
  --models opus,luna    only models whose slug contains one of these
  --max-spend 50        stop starting new calls once this run has spent $50
"""

import argparse
import json
import os
import random
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

import config as cfgmod
import prompts

API = "https://openrouter.ai/api/v1"


# ---------------------------------------------------------------- questions

def load_mcq(path, limit=None):
    with open(path, encoding="utf-8") as f:
        qs = [q for q in json.load(f) if q["usable"]]
    return qs[:limit] if limit else qs


def sample(questions, n, seed=7):
    """n questions: half text-only, half with figures, each half split evenly between banks."""
    if n % 4:
        sys.exit("--sample must be a multiple of 4 (text/figure x ACCSAP/CATHSAP)")
    rng = random.Random(seed)
    out = []
    for with_fig in (False, True):
        for bank in ("accsap", "cathsap"):
            pool = [q for q in questions if q["has_image"] == with_fig and q["bank"] == bank]
            out += rng.sample(pool, n // 4)
    return out


# ---------------------------------------------------------------- answers

STRICT = re.compile(r"^\W*(?:final\s+)?answer\W*:\W*\(?([A-E])\)?\W*$", re.I)
LENIENT = re.compile(r"answer\W{0,4}(?:is\s*)?[:\-]?\W{0,4}\(?([A-E])\b", re.I)


def extract_letter(text):
    """Letter from the reply, and how it was found.

    strict:  the last non-empty line is "Answer: X" (allowing bold, brackets, a full stop)
    lenient: the last "Answer: X"-like phrase anywhere in the reply
    none:    no letter; the question counts as answered incorrectly
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if lines:
        m = STRICT.match(lines[-1])
        if m:
            return m.group(1).upper(), "strict"
    found = LENIENT.findall(text or "")
    if found:
        return found[-1].upper(), "lenient"
    return "?", "none"


# ---------------------------------------------------------------- HTTP

class OutOfCredit(Exception):
    pass


def http(method, url, key, body=None, timeout=60):
    req = urllib.request.Request(
        url, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def generation_stats(key, gen_id, tries=6):
    """OpenRouter's own record of the call: timings, host, native token counts.

    It can take a few seconds to appear after the response, so poll briefly.
    """
    for i in range(tries):
        try:
            d = http("GET", f"{API}/generation?id={gen_id}", key, timeout=30)["data"]
            return {
                "or_latency_ms": d.get("latency"),               # time to first token
                "or_generation_time_ms": d.get("generation_time"),
                "or_moderation_latency_ms": d.get("moderation_latency"),
                "or_provider_name": d.get("provider_name"),
                "or_total_cost": d.get("total_cost"),
                "or_native_tokens_prompt": d.get("native_tokens_prompt"),
                "or_native_tokens_completion": d.get("native_tokens_completion"),
                "or_native_tokens_reasoning": d.get("native_tokens_reasoning"),
                "or_num_media_prompt": d.get("num_media_prompt"),
            }
        except urllib.error.HTTPError as e:
            if e.code != 404:
                return {"or_stats_error": f"HTTP {e.code}"}
        except Exception as e:
            return {"or_stats_error": repr(e)[:200]}
        time.sleep(1.5 * (i + 1))
    return {"or_stats_error": "not available"}


def ask(key, model, settings, messages):
    """One call, with retries. Returns (response, attempt seconds, attempt errors)."""
    body = {
        "model": model["slug"],
        "messages": messages,
        "reasoning": {"effort": settings["reasoning_effort"]},
        "max_tokens": settings["max_tokens"],
        "provider": {
            "only": [model["host"]],
            "allow_fallbacks": False,
            # per-model override (DeepSeek only, see config.yaml); everyone else uses the setting
            "data_collection": model.get("data_collection", settings.get("data_collection", "deny")),
        },
        "usage": {"include": True},
    }
    errors = []
    for attempt in range(1, settings["max_attempts"] + 1):
        wait = min(10 * 2 ** (attempt - 1), 120)       # 10, 20, 40, 80, 120 s
        t0 = time.perf_counter()
        try:
            d = http("POST", f"{API}/chat/completions", key, body, timeout=settings["request_timeout_s"])
            if "error" in d:
                raise RuntimeError(json.dumps(d["error"])[:300])
            return d, time.perf_counter() - t0, errors
        except urllib.error.HTTPError as e:
            msg = f"HTTP {e.code}: {e.read()[:4000].decode(errors='replace')}"
            if e.code == 402:
                raise OutOfCredit(msg)
            errors.append(msg)
            if e.code not in (408, 429, 500, 502, 503, 504):
                break
            retry_after = (e.headers or {}).get("Retry-After")
            if retry_after and retry_after.strip().isdigit():
                wait = min(max(int(retry_after), wait), 300)   # the host's own hint, if longer
        except Exception as e:
            errors.append(repr(e)[:300])
        if attempt < settings["max_attempts"]:
            time.sleep(wait * random.uniform(1.0, 1.25))     # jitter (upward only), so throttled calls do not retry in lockstep
    raise RuntimeError(" | ".join(errors))


# ---------------------------------------------------------------- one task

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def work(key, model, q, settings, image_dir, context, sources, tag):
    base = {
        "tag": tag, "id": q["id"], "bank": q["bank"], "module": q["module"],
        "has_figure": q["has_image"], "n_figures": len(q["figures"]) + len(q["option_images"]),
        "model": model["slug"], "host_requested": model["host"],
        "data_collection": model.get("data_collection", settings.get("data_collection", "deny")),
        "reasoning_effort": settings["reasoning_effort"], "max_tokens": settings["max_tokens"],
        "per_model_concurrency": settings["per_model_concurrency"], "rag": bool(context), "context_sources": sources,
        "answer": q["answer"],
    }
    started = now()
    t_all = time.perf_counter()
    try:
        d, wall, attempt_errors = ask(key, model, settings, prompts.mcq_messages(q, image_dir, context))
    except OutOfCredit:
        raise
    except Exception as e:
        return {**base, "error": str(e)[:8000], "started_at": started, "finished_at": now(),
                "total_s": round(time.perf_counter() - t_all, 2)}
    finished = now()
    choice = d["choices"][0]
    msg = choice.get("message") or {}
    reply = msg.get("content") or ""
    pred, how = extract_letter(reply)
    u = d.get("usage") or {}
    rec = {
        **base,
        "pred": pred, "correct": int(pred == q["answer"]), "parse": how,
        "finish_reason": choice.get("finish_reason"),
        "native_finish_reason": choice.get("native_finish_reason"),
        "truncated": choice.get("finish_reason") == "length",
        "provider": d.get("provider"), "model_returned": d.get("model"), "generation_id": d.get("id"),
        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "cost": u.get("cost"),
        "wall_s": round(wall, 2),                                  # the attempt that succeeded
        "total_s": round(time.perf_counter() - t_all, 2),          # including retries
        "attempts": len(attempt_errors) + 1, "attempt_errors": attempt_errors,
        "started_at": started, "finished_at": finished,
        "reply": reply, "reasoning": msg.get("reasoning"),
    }
    if d.get("id"):
        rec.update(generation_stats(key, d["id"]))
    return rec


# ---------------------------------------------------------------- run

def load_records(path):
    if not path.exists():
        return []
    out, bad = [], 0
    with path.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                bad += 1    # a line cut short by a crash mid-write; that call is simply redone
    if bad:
        print(f"note: skipped {bad} unreadable line(s) in {path} (cut short by an interruption; those calls will be redone)")
    return out


def summarise(records):
    latest = {}
    for r in records:
        k = (r["model"], r["id"])
        if "error" not in r or k not in latest:
            latest[k] = r
    by_model = defaultdict(list)
    for r in latest.values():
        by_model[r["model"]].append(r)
    print(f"\n{'model':36s} {'done':>5s} {'err':>4s} {'acc':>6s} {'no ans':>6s} {'cut':>4s} {'cost $':>8s} {'med s':>6s}")
    total = 0.0
    for m in sorted(by_model):
        rs = by_model[m]
        ok = [r for r in rs if "error" not in r]
        cost = sum(r.get("cost") or 0 for r in ok)
        total += cost
        walls = sorted(r["wall_s"] for r in ok)
        acc = sum(r["correct"] for r in ok) / len(ok) if ok else 0
        print(f"{m:36s} {len(ok):5d} {len(rs) - len(ok):4d} {acc:6.1%} "
              f"{sum(r['pred'] == '?' for r in ok):6d} {sum(bool(r['truncated']) for r in ok):4d} "
              f"{cost:8.2f} {walls[len(walls) // 2] if walls else 0:6.1f}")
    print(f"total cost on disk for this tag: ${total:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tag", required=True, help="names the run: run1, run2, rag, pilot, ...")
    ap.add_argument("--rag", action="store_true", help="add retrieved passages to each question")
    ap.add_argument("--models", default=None, help="comma-separated substrings of model slugs")
    ap.add_argument("--sample", type=int, default=None, help="stratified sample of N questions (pilot)")
    ap.add_argument("--ids-file", default=None, help="only the question ids listed in this file")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-spend", type=float, default=None, help="stop starting new calls past this many dollars")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and one request; make no calls")
    ap.add_argument("--status", action="store_true", help="show how far this run has got; make no calls")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    settings = cfg["settings"]
    run = cfg["run"]
    models = cfgmod.get_models(cfg, [p.strip().lower() for p in args.models.split(",")] if args.models else None)
    if not models:
        sys.exit(f"no models matched --models {args.models}")
    image_dir = Path(run["image_dir"])

    questions = load_mcq(run["mcq_path"])
    if args.ids_file:
        keep = {ln.split(",")[0].strip() for ln in Path(args.ids_file).read_text().splitlines() if ln.strip()}
        questions = [q for q in questions if q["id"] in keep]
    if args.sample:
        questions = sample(questions, args.sample)
    if args.limit:
        questions = questions[: args.limit]

    out_dir = Path(run["out_dir"]) / args.tag
    out_path = out_dir / "responses.jsonl"
    existing = load_records(out_path)
    done = {(r["model"], r["id"]) for r in existing if "error" not in r}
    # question-major order: a partial run covers every model evenly, and load is spread over hosts
    tasks = [(m, q) for q in questions for m in models if (m["slug"], q["id"]) not in done]

    n_fig = sum(q["has_image"] for q in questions)
    print(f"tag {args.tag} -> {out_path}")
    print(f"questions {len(questions)} ({len(questions) - n_fig} text-only, {n_fig} with figures) x "
          f"{len(models)} models; {len(done)} already done; {len(tasks)} calls to make")
    print(f"reasoning {settings['reasoning_effort']}, max_tokens {settings['max_tokens']}, "
          f"{settings['per_model_concurrency']} parallel calls per model, rag {'on' if args.rag else 'off'}, "
          f"max spend {'$%.2f' % args.max_spend if args.max_spend else 'none'}")

    if args.status:
        current = {m["slug"] for m in models}
        errors_only = {(r["model"], r["id"]) for r in existing if "error" in r and r["model"] in current} - done
        left = defaultdict(int)
        for m, _ in tasks:
            left[m["slug"]] += 1
        print(f"\nprogress: {len(done)} of {len(done) + len(tasks)} calls answered "
              f"({len(done) / max(1, len(done) + len(tasks)):.0%}); {len(errors_only)} failed so far and will be retried")
        if left:
            print("calls still to make, by model: " + ", ".join(f"{k.split('/')[-1]} {v}" for k, v in sorted(left.items())))
        inv = out_dir / "invocations.jsonl"
        if inv.exists():
            runs = {}
            for r in load_records(inv):
                runs.setdefault(r["invocation"], {}).update(r)
            print("\nstarts and resumes of this run:")
            for r in runs.values():
                print(f"  {r['started_at']} -> {r.get('finished_at', 'did not finish cleanly (crash or kill)')}  "
                      f"planned {r['calls_planned']} calls  spent ${r.get('spent', 0):.2f}  {r.get('stopped', '')}")
        summarise(existing)
        return

    contexts, sources = {}, {}
    if args.rag:
        from retrieval import Retriever, format_context
        retriever = Retriever(cfgmod.get_rag(cfg))
        ctx_path = out_dir / "contexts.jsonl"
        if ctx_path.exists():
            for r in load_records(ctx_path):
                contexts[r["id"]], sources[r["id"]] = r["context"], r["sources"]
        # retrieve sequentially (the local Qdrant store does not want concurrent readers), once per question
        todo = [q for q in questions if q["id"] not in contexts]
        out_dir.mkdir(parents=True, exist_ok=True)
        with ctx_path.open("a", encoding="utf-8") as f:
            for q in todo:
                hits = retriever.retrieve(q["question"])
                contexts[q["id"]] = format_context(hits)
                sources[q["id"]] = [{"source": h.get("source"), "chunk_id": h.get("chunk_id"),
                                     "score": h.get("score"), "rrf": h.get("rrf")} for h in hits]
                f.write(json.dumps({"id": q["id"], "context": contexts[q["id"]], "sources": sources[q["id"]]}) + "\n")
        retriever.close()
        print(f"context: {len(contexts)} questions with retrieved passages")

    if args.dry_run:
        if tasks:
            m, q = tasks[0]
            msgs = prompts.mcq_messages(q, image_dir, contexts.get(q["id"], ""))
            for part in msgs[1]["content"]:
                if part["type"] == "image_url":
                    part["image_url"]["url"] = part["image_url"]["url"][:40] + "...(image)"
            print(f"\nexample request for {m['slug']} on {q['id']}:")
            print(json.dumps({"model": m["slug"], "provider": {"only": [m["host"]]}, "messages": msgs}, indent=1)[:4000])
        missing = [f["file"] for q in questions for f in q["figures"] if not (image_dir / f["file"]).exists()]
        print(f"\nmissing image files: {len(missing)} {missing[:5]}")
        return

    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set (put it in .env)")

    out_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stop = threading.Event()
    stop_reason = []
    spent = [0.0]

    def job(task):
        m, q = task
        if stop.is_set():
            return None
        try:
            rec = work(key, m, q, settings, image_dir, contexts.get(q["id"], ""), sources.get(q["id"]), args.tag)
        except OutOfCredit as e:
            stop.set(); stop_reason.append(f"out of credit: {e}")
            return None
        with lock:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            spent[0] += rec.get("cost") or 0
            if args.max_spend and spent[0] >= args.max_spend and not stop.is_set():
                stop.set(); stop_reason.append(f"max spend ${args.max_spend:.2f} reached")
            status = rec.get("error", "")[:70] or f"{rec['pred']}/{rec['answer']} ${rec.get('cost') or 0:.4f} {rec['wall_s']}s"
            print(f"[${spent[0]:8.2f}] {m['slug']:36s} {q['id']:18s} {status}", flush=True)
        return rec

    # Each model gets its own fixed number of parallel calls. All models run at
    # the same time, a slow model cannot hold up a fast one, and every model
    # sees the same load from us, which keeps response times comparable.
    # A run started in the background (nohup ... &) ignores Ctrl+C, so a plain
    # `kill <pid>` (SIGTERM) gets the same clean stop as Ctrl+C.
    def _stop_signal(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, _stop_signal)
    signal.signal(signal.SIGTERM, _stop_signal)

    lanes = settings["per_model_concurrency"]
    inv_path = out_dir / "invocations.jsonl"
    inv_id = now()
    with inv_path.open("a", encoding="utf-8") as g:
        g.write(json.dumps({"invocation": inv_id, "event": "start", "started_at": inv_id,
                            "calls_planned": len(tasks), "already_done": len(done), "argv": sys.argv[1:],
                            "settings": settings, "models": models, "rag": args.rag}) + "\n")
    t0 = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as f:
        pools = {m["slug"]: ThreadPoolExecutor(lanes, thread_name_prefix=m["slug"].split("/")[-1]) for m in models}
        try:
            futures = [pools[m["slug"]].submit(job, (m, q)) for m, q in tasks]
            for fut in futures:
                fut.result()
        except KeyboardInterrupt:
            # Ctrl+C: start nothing new, let calls already in progress finish and be saved
            stop.set(); stop_reason.append("interrupted by user")
            print("\nstopping: waiting for calls in progress to finish (Ctrl+C again to quit at once; "
                  "those calls are then simply redone next time)", flush=True)
        finally:
            for p in pools.values():
                p.shutdown(wait=True, cancel_futures=True)
    with inv_path.open("a", encoding="utf-8") as g:
        g.write(json.dumps({"invocation": inv_id, "event": "finish", "finished_at": now(),
                            "spent": round(spent[0], 4), "stopped": "; ".join(stop_reason)}) + "\n")
    print(f"\nfinished in {(time.perf_counter() - t0) / 60:.1f} min; spent ${spent[0]:.2f} in this invocation")
    if stop_reason:
        print("STOPPED EARLY: " + "; ".join(stop_reason) + " (re-run the same command to continue)")
    summarise(load_records(out_path))


if __name__ == "__main__":
    main()
