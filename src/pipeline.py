import argparse
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
import litellm

import config as cfgmod
import jev
import prompts
from retrieval import Retriever, format_context

load_dotenv(override=True)


def ask(model_cfg, messages, json_mode=False, _retry=True, _credit_tries=5):
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        resp = litellm.completion(
            model=model_cfg["model"],
            messages=messages,
            temperature=model_cfg["temperature"],
            max_tokens=model_cfg["max_tokens"],
            timeout=120,
            **kwargs,
        )
    except Exception as e:
        if json_mode and _retry and ("response_format" in str(e) or "UnsupportedParams" in type(e).__name__):
            return ask(model_cfg, messages, json_mode=False, _retry=False, _credit_tries=_credit_tries)
        if "402" in str(e) or "credits" in str(e):
            if _credit_tries > 0:
                wait = min(2 ** (6 - _credit_tries), 30)
                print(f"402 credit/settle error, retrying in {wait}s ({_credit_tries} left): {str(e)[:120]}")
                time.sleep(wait)
                return ask(model_cfg, messages, json_mode, _retry, _credit_tries - 1)
        raise
    content = resp.choices[0].message.content
    if content is None and _retry:
        return ask({**model_cfg, "max_tokens": model_cfg["max_tokens"] * 4}, messages, json_mode, _retry=False)
    if content is None:
        raise RuntimeError(f"Empty response from {model_cfg['model']} even at {model_cfg['max_tokens']} tokens")
    return content.strip()


def parse_judge(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```\w*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    try:
        data = json.loads(cleaned)
        return float(data["score"]), str(data.get("rationale", ""))
    except Exception:
        return 0.0, text[:500]


def load_questions(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_answer_rationale(text):
    letter = extract_letter(text)
    m = re.search(r"rationale\s*:\s*(.+)", text, re.I | re.S)
    rationale = re.sub(r"\s+", " ", m.group(1)).strip()[:300] if m else ""
    return letter, rationale


def load_drafts(path):
    latest = {}
    for r in load_done(path):
        latest[(r["id"], r["responder"])] = r
    drafts = {}
    for (qid, model), r in latest.items():
        drafts.setdefault(qid, {})[model] = r.get("reply", "")
    return drafts


def run_council(cfg, questions, run, args, retriever=None):
    responders = cfgmod.get_responders(cfg)
    judge_cfg = cfgmod.get_judge(cfg)
    drafts = load_drafts(run["mcq_graded_path"])
    out_path = Path(run.get("mcq_council_path", "outputs/mcq_council.csv"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    context_cache = {}

    def get_context(question):
        """Reviewers see retrieved context; the judge never does.

        The judge picks between the reviewers' answers, so giving it the same
        passages they reasoned from would let it re-derive the answer instead of
        weighing their arguments, and would make the arm look better than it is.
        """
        if not retriever:
            return ""
        if question not in context_cache:
            try:
                context_cache[question] = format_context(retriever.retrieve(question))
            except Exception as e:
                print(f"RAG retrieve failed for {question[:40]}..., continuing without context: {e}")
                context_cache[question] = ""
        return context_cache[question]

    done = set()
    if args.resume and out_path.exists():
        done = {
            r["id"]
            for r in csv.DictReader(open(out_path, newline="", encoding="utf-8"))
            if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0
        }

    missing = [q["id"] for q in questions if q["id"] not in drafts]
    todo = [q for q in questions if q["id"] in drafts and q["id"] not in done]
    print(f"council: {len(todo)} questions to run, {len(done)} already done, {len(missing)} missing drafts")

    def work(q):
        t0 = time.perf_counter()
        context = get_context(q["question"])
        reviews, revised, raw_reviews = [], {}, []
        for r in responders:
            draft = drafts[q["id"]].get(r["model"], "")
            if not draft:
                continue
            reviewer = cfgmod.get_reviewer_for(cfg, r["model"])
            text = ask(reviewer, prompts.reviewer_mcq_messages(q["question"], q["options"], draft, context))
            letter, rationale = parse_answer_rationale(text)
            revised[r["model"].rsplit("/", 1)[-1]] = letter
            reviews.append({"letter": letter, "rationale": rationale, "model": r["model"]})
            raw_reviews.append(
                {
                    "letter": extract_letter(draft),
                    "rationale": re.sub(r"\s+", " ", draft).strip()[:300],
                    "model": r["model"],
                }
            )
        jtext = ask(judge_cfg, prompts.judge_mcq_messages(q["question"], q["options"], reviews))
        jpred, jrat = parse_answer_rationale(jtext)
        ctext = ask(judge_cfg, prompts.judge_mcq_messages(q["question"], q["options"], raw_reviews))
        cpred, _ = parse_answer_rationale(ctext)
        t1 = time.perf_counter()
        print(f"{q['id']}: council={jpred} raw={cpred} key={q['answer']}")
        return {
            "id": q["id"],
            "bank": q["bank"],
            "module": q["module"],
            "answer": q["answer"],
            "judge_pred": jpred,
            "judge_correct": int(jpred == q["answer"]),
            "judge_raw_pred": cpred,
            "judge_raw_correct": int(cpred == q["answer"]),
            "revised": json.dumps(revised, ensure_ascii=False),
            "reviews": json.dumps(
                [{"model": r["model"].rsplit("/", 1)[-1], "letter": r["letter"], "rationale": r["rationale"]} for r in reviews],
                ensure_ascii=False,
            ),
            "judge_rationale": jrat,
            "judge_model": judge_cfg["model"],
            "rag_enabled": int(bool(context)),
            "context_sources": ",".join(
                sorted({line.split(")")[0].split("(")[-1] for line in context.split("\n\n") if line.startswith("[")})
            ),
            "latency_total_s": round(t1 - t0, 2),
        }

    import threading

    if retriever and todo:
        unique = {q["question"] for q in todo}
        t_pre = time.perf_counter()
        for question in unique:
            get_context(question)
        missing_ctx = sum(1 for v in context_cache.values() if not v)
        print(
            f"context: prefetched {len(unique)} questions in {time.perf_counter() - t_pre:.1f}s "
            f"({missing_ctx} without context)"
        )

    lock = threading.Lock()
    mode = "a" if args.resume else "w"
    with ThreadPoolExecutor(max_workers=8) as ex, open(out_path, mode, newline="", encoding="utf-8") as f:
        w = None
        futures = [ex.submit(work, q) for q in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                    if f.tell() == 0:
                        w.writeheader()
                w.writerow(rec)
                f.flush()

    rows = [r for r in csv.DictReader(open(out_path, newline="", encoding="utf-8")) if float(r["latency_total_s"]) >= 0]
    if rows:
        acc = sum(int(r["judge_correct"]) for r in rows) / len(rows)
        racc = sum(int(r["judge_raw_correct"]) for r in rows) / len(rows)
        print(f"\ncouncil n={len(rows)} acc={acc:.1%}  (judge without review: {racc:.1%})")
        print(f"wrote {out_path}")


def run_jev(cfg, questions, run, args):
    jev_cfg = cfg.get("jev", {})
    model = jev_cfg.get("model", jev.DEFAULT_MODEL)
    out_path = Path(run.get("mcq_jev_path", "outputs/mcq_jev.csv"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if args.resume and out_path.exists():
        done = {
            r["id"]
            for r in csv.DictReader(open(out_path, newline="", encoding="utf-8"))
            if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0
        }
    todo = [q for q in questions if q["id"] not in done]
    print(f"jev: {len(todo)} questions to run, {len(done)} already done (model {model})")

    def work(q):
        t0 = time.perf_counter()
        try:
            res = jev.ask_choice(q["question"], q["options"], model=model)
            t1 = time.perf_counter()
            pred = (res["choice"] or "?")[:1].upper() or "?"
            correct = int(pred == q["answer"])
            print(f"{q['id']}: jev={pred} key={q['answer']} conf={res['confidence']}")
            return {
                "id": q["id"],
                "bank": q["bank"],
                "module": q["module"],
                "answer": q["answer"],
                "model": res["model"],
                "pred": pred,
                "correct": correct,
                "confidence": res["confidence"],
                "probabilities": json.dumps(res["probabilities"], ensure_ascii=False),
                "refused": int(res["refused"]),
                "cost": res["cost"],
                "input_tokens": res["input_tokens"],
                "latency_total_s": round(t1 - t0, 2),
            }
        except Exception as e:
            print(f"FAILED {q['id']} {model}: {e}")
            return {
                "id": q["id"],
                "bank": q["bank"],
                "module": q["module"],
                "answer": q["answer"],
                "model": model,
                "pred": "?",
                "correct": 0,
                "confidence": None,
                "probabilities": "{}",
                "refused": 0,
                "cost": None,
                "input_tokens": None,
                "latency_total_s": -1.0,
            }

    import threading

    lock = threading.Lock()
    mode = "a" if args.resume else "w"
    with ThreadPoolExecutor(max_workers=8) as ex, open(out_path, mode, newline="", encoding="utf-8") as f:
        w = None
        futures = [ex.submit(work, q) for q in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                    if f.tell() == 0:
                        w.writeheader()
                w.writerow(rec)
                f.flush()

    rows = [r for r in csv.DictReader(open(out_path, newline="", encoding="utf-8")) if float(r["latency_total_s"]) >= 0]
    if rows:
        acc = sum(int(r["correct"]) for r in rows) / len(rows)
        cost = sum(float(r["cost"] or 0) for r in rows)
        lat = sorted(float(r["latency_total_s"]) for r in rows)
        print(f"\njev n={len(rows)} acc={acc:.1%} cost=${cost:.2f} median={lat[len(lat)//2]:.2f}s")
        print(f"wrote {out_path}")


def load_done(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("latency_total_s") and float(r["latency_total_s"]) >= 0]


def load_mcq(path, limit=None):
    with open(path, encoding="utf-8") as f:
        qs = [q for q in json.load(f) if q["usable"]]
    return qs[:limit] if limit else qs


def extract_letter(text):
    t = text.strip()
    if re.fullmatch(r"[A-E]", t):
        return t
    bold = re.findall(r"\*\*\s*([A-E])\s*\*\*", t)
    if bold:
        return bold[-1]
    marker = re.findall(
        r"(?:final answer|answer|correct option|correct choice|best answer|the answer is)\s*(?:is|:)?\s*\(?([A-E])\b",
        t,
        re.I,
    )
    if marker:
        return marker[-1].upper()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if lines and re.fullmatch(r"[A-E][\.\)]?", lines[-1], re.I):
        return lines[-1][0].upper()
    letters = set(re.findall(r"\b([A-E])\b", t.upper()))
    if len(letters) == 1:
        return letters.pop()
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["esc", "mcq", "council", "jev"], default="esc")
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="skip tasks already successfully graded in the output file")
    ap.add_argument("--redo-bad", action="store_true", help="re-run pairs whose stored reply yields no extractable letter")
    ap.add_argument("--rag", action="store_true", help="force guideline retrieval even if rag.enabled is false")
    ap.add_argument("--ids-file", default=None, help="restrict to question ids listed in this CSV/text file")
    ap.add_argument("--models", default=None, help="comma-separated substrings to restrict responders, e.g. opus,sol,gemini-3.8")
    ap.add_argument("--tag", default=None, help="suffix output files, e.g. --tag ragpilot -> outputs/mcq_graded_ragpilot.csv")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    if args.models:
        pats = [p.strip().lower() for p in args.models.split(",") if p.strip()]
        keep = [e for e in cfg.get("responders", []) if any(p in e["model"].lower() for p in pats)]
        if not keep:
            raise SystemExit(f"no responders matched --models {args.models}")
        cfg["responders"] = keep
    responders = cfgmod.get_responders(cfg)
    run = cfg["run"]
    if args.tag:
        for key in ("raw_path", "graded_path", "mcq_raw_path", "mcq_graded_path", "mcq_council_path", "mcq_jev_path"):
            if key in run:
                p = Path(run[key])
                run[key] = str(p.with_name(f"{p.stem}_{args.tag}{p.suffix}"))
        print(f"tag: {args.tag} -> {run['mcq_graded_path']}")
    print(f"panel: {', '.join(r['model'].rsplit('/', 1)[-1] for r in responders)}")

    allowed = None
    if args.ids_file:
        allowed = {
            line.split(",")[0].strip()
            for line in Path(args.ids_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("id,")
        }
        print(f"ids-file: {len(allowed)} ids")

    def take(qs):
        qs = [q for q in qs if allowed is None or q["id"] in allowed]
        return qs[: args.limit] if args.limit else qs

    if args.no_rag:
        rag_cfg = None
    elif args.rag:
        rag_cfg = cfg.get("rag")
        if not rag_cfg:
            raise SystemExit("--rag given but config has no rag block")
    else:
        rag_cfg = cfgmod.get_rag(cfg)
    retriever = None
    if rag_cfg:
        try:
            retriever = Retriever(rag_cfg)
            print(f"rag: {rag_cfg.get('collection')} top-{rag_cfg.get('top_k', 5)}")
        except Exception as e:
            if args.rag:
                raise SystemExit(f"RAG requested but unavailable: {e}")
            print(f"RAG unavailable, continuing without context: {e}")
            retriever = None
    else:
        print("rag: off")

    if args.mode == "jev":
        run_jev(cfg, take(load_mcq(run["mcq_path"])), run, args)
        return

    if args.mode == "mcq":
        questions = take(load_mcq(run["mcq_path"]))
        raw_path, graded_path = run["mcq_raw_path"], run["mcq_graded_path"]
    else:
        questions = take(load_questions(run["questions_path"]))
        raw_path, graded_path = run["raw_path"], run["graded_path"]

    if args.mode == "council":
        run_council(cfg, take(load_mcq(run["mcq_path"])), run, args, retriever)
        return

    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    Path(graded_path).parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if args.resume:
        latest = {}
        for r in load_done(graded_path):
            latest[(r["id"], r["responder"])] = r
        done = set(latest)
        if args.redo_bad:
            bad = {k for k, r in latest.items() if extract_letter(r.get("reply") or "") == "?"}
            done -= bad
            if bad:
                print(f"redo-bad: re-running {len(bad)} ambiguous replies")
        if done:
            print(f"resume: {len(done)} completed results found, skipping them")

    context_cache = {}

    def get_context(question):
        if not retriever:
            return ""
        if question in context_cache:
            return context_cache[question]
        try:
            context = format_context(retriever.retrieve(question))
        except Exception as e:
            print(f"RAG retrieve failed for {question[:40]}..., continuing without context: {e}")
            context = ""
        context_cache[question] = context
        return context

    def work_esc(q, responder):
        try:
            reviewer = cfgmod.get_reviewer_for(cfg, responder["model"])
            context = get_context(q["question"])
            judge_cfg = cfgmod.get_judge(cfg)

            t0 = time.perf_counter()
            draft = ask(responder, prompts.responder_messages(q["question"], context))
            t1 = time.perf_counter()
            revised = ask(reviewer, prompts.reviewer_messages(q["question"], draft, context))
            t2 = time.perf_counter()
            judge_text = ask(judge_cfg, prompts.judge_messages(q["question"], q["reference_answer"], revised), json_mode=True)
            t3 = time.perf_counter()
            score, rationale = parse_judge(judge_text)
            print(f"{q['id']} {responder['model'].rsplit('/', 1)[-1]}: {score:.2f}")

            return {
                "id": q["id"],
                "category": q.get("category", ""),
                "question": q["question"],
                "reference_answer": q["reference_answer"],
                "responder": responder["model"],
                "reviewer": reviewer["model"],
                "judge": judge_cfg["model"],
                "draft": draft,
                "final": revised,
                "score": score,
                "rationale": rationale,
                "correct": int(score >= run.get("similarity_threshold", 0.5)),
                "rag_enabled": int(bool(context)),
                "context": context,
                "latency_responder_s": round(t1 - t0, 2),
                "latency_reviewer_s": round(t2 - t1, 2),
                "latency_judge_s": round(t3 - t2, 2),
                "latency_total_s": round(t3 - t0, 2),
            }
        except Exception as e:
            print(f"FAILED {q['id']} {responder['model']}: {e}")
            return {
                "id": q["id"],
                "category": q.get("category", ""),
                "question": q["question"],
                "reference_answer": q["reference_answer"],
                "responder": responder["model"],
                "reviewer": "",
                "judge": "",
                "draft": "",
                "final": "",
                "score": -1.0,
                "rationale": f"ERROR: {e}",
                "correct": 0,
                "rag_enabled": 0,
                "context": "",
                "latency_responder_s": -1.0,
                "latency_reviewer_s": -1.0,
                "latency_judge_s": -1.0,
                "latency_total_s": -1.0,
            }

    def work_mcq(q, responder):
        try:
            context = get_context(q["question"])
            t0 = time.perf_counter()
            reply = ask(responder, prompts.mcq_messages(q["question"], q["options"], context))
            t1 = time.perf_counter()
            pred = extract_letter(reply)
            correct = int(pred == q["answer"])
            print(f"{q['id']} {responder['model'].rsplit('/', 1)[-1]}: {pred} ({'+' if correct else '-'})")

            return {
                "id": q["id"],
                "bank": q["bank"],
                "module": q["module"],
                "question": q["question"],
                "answer": q["answer"],
                "responder": responder["model"],
                "reply": reply,
                "pred": pred,
                "correct": correct,
                "rag_enabled": int(bool(context)),
                "context": context,
                "latency_total_s": round(t1 - t0, 2),
            }
        except Exception as e:
            print(f"FAILED {q['id']} {responder['model']}: {e}")
            return {
                "id": q["id"],
                "bank": q["bank"],
                "module": q["module"],
                "question": q["question"],
                "answer": q["answer"],
                "responder": responder["model"],
                "reply": "",
                "pred": "?",
                "correct": 0,
                "rag_enabled": 0,
                "context": f"ERROR: {e}",
                "latency_total_s": -1.0,
            }

    work = work_mcq if args.mode == "mcq" else work_esc
    tasks = [(q, r) for q in questions for r in responders if (q["id"], r["model"]) not in done]
    print(f"{args.mode}: {len(questions)} questions x {len(responders)} models = {len(tasks)} calls to run")

    # Retrieve sequentially: the local Qdrant store is SQLite-backed and does not
    # want eight concurrent readers, and each question is retrieved once anyway.
    if retriever:
        unique = {q["question"] for q, _ in tasks}
        t_pre = time.perf_counter()
        for question in unique:
            get_context(question)
        missing = sum(1 for v in context_cache.values() if not v)
        print(
            f"context: prefetched {len(unique)} questions in {time.perf_counter() - t_pre:.1f}s "
            f"({missing} without context)"
        )

    import threading

    lock = threading.Lock()
    fresh_rows = []
    fieldnames = None

    t_start = time.perf_counter()
    raw_mode = "a" if args.resume else "w"
    with ThreadPoolExecutor(max_workers=8) as ex, open(raw_path, raw_mode, encoding="utf-8") as raw_file, open(
        graded_path, raw_mode, newline="", encoding="utf-8"
    ) as graded_file:
        w = None
        futures = [ex.submit(work, q, r) for q, r in tasks]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                if w is None:
                    w = csv.DictWriter(graded_file, fieldnames=list(rec.keys()))
                    if graded_file.tell() == 0:
                        w.writeheader()
                raw_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                raw_file.flush()
                w.writerow(rec)
                graded_file.flush()
                fresh_rows.append(rec)
    wall = time.perf_counter() - t_start

    if retriever:
        retriever.close()

    all_rows = load_done(graded_path) if args.resume else fresh_rows
    failed = sum(1 for r in fresh_rows if float(r["latency_total_s"]) < 0)
    print(f"\n{len(fresh_rows)} new records ({failed} failed) in {wall/60:.1f} min; {len(all_rows)} total on disk")
    if args.mode == "mcq":
        by_model = {}
        for r in all_rows:
            by_model.setdefault(r["responder"], []).append(r)
        print(f"{'model':28s} {'acc':>6s} {'n':>5s} {'median s':>9s}")
        for model, rows in sorted(by_model.items()):
            ok = sum(1 for r in rows if r["correct"] in ("1", 1))
            lats = sorted(float(r["latency_total_s"]) for r in rows if float(r["latency_total_s"]) >= 0)
            med = lats[len(lats) // 2] if lats else 0
            print(f"  {model.rsplit('/', 1)[-1]:26s} {ok/len(rows):6.1%} {len(rows):5d} {med:8.1f}s")
    else:
        by_model = {}
        for r in all_rows:
            if float(r["latency_total_s"]) >= 0:
                by_model.setdefault(r["responder"], []).append(float(r["latency_total_s"]))
        for model, lats in sorted(by_model.items()):
            lats.sort()
            print(f"  {model.rsplit('/', 1)[-1]:24s} median {lats[len(lats)//2]:5.1f}s  max {max(lats):5.1f}s")


if __name__ == "__main__":
    main()
