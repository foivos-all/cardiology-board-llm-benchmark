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
import prompts
from retrieval import Retriever, format_context

load_dotenv()


def ask(model_cfg, messages, json_mode=False, _retry=True):
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        resp = litellm.completion(
            model=model_cfg["model"],
            messages=messages,
            temperature=model_cfg["temperature"],
            max_tokens=model_cfg["max_tokens"],
            **kwargs,
        )
    except Exception as e:
        if json_mode and _retry and ("response_format" in str(e) or "UnsupportedParams" in type(e).__name__):
            return ask(model_cfg, messages, json_mode=False, _retry=False)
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
    m = re.search(r"\b([A-E])\b", text.upper())
    return m.group(1) if m else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["esc", "mcq"], default="esc")
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="skip tasks already successfully graded in the output file")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    responders = cfgmod.get_responders(cfg)
    run = cfg["run"]

    rag_cfg = None if args.no_rag else cfgmod.get_rag(cfg)
    retriever = None
    if rag_cfg:
        try:
            retriever = Retriever(rag_cfg)
        except Exception as e:
            print(f"RAG unavailable, continuing without context: {e}")
            retriever = None

    if args.mode == "mcq":
        questions = load_mcq(run["mcq_path"], args.limit)
        raw_path, graded_path = run["mcq_raw_path"], run["mcq_graded_path"]
    else:
        questions = load_questions(run["questions_path"])
        if args.limit:
            questions = questions[: args.limit]
        raw_path, graded_path = run["raw_path"], run["graded_path"]

    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    Path(graded_path).parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if args.resume:
        done = {(r["id"], r["responder"]) for r in load_done(graded_path)}
        if done:
            print(f"resume: {len(done)} completed results found, skipping them")

    def get_context(question):
        if not retriever:
            return ""
        try:
            return format_context(retriever.retrieve(question))
        except Exception as e:
            print(f"RAG retrieve failed for {question[:40]}..., continuing without context: {e}")
            return ""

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
                "context": "",
                "latency_total_s": -1.0,
            }

    work = work_mcq if args.mode == "mcq" else work_esc
    tasks = [(q, r) for q in questions for r in responders if (q["id"], r["model"]) not in done]
    print(f"{args.mode}: {len(questions)} questions x {len(responders)} models = {len(tasks)} calls to run")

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
