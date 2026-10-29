import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-rag", action="store_true")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    responders = cfgmod.get_responders(cfg)
    judge_cfg = cfgmod.get_judge(cfg)
    run = cfg["run"]
    threshold = run.get("similarity_threshold", 0.5)

    rag_cfg = None if args.no_rag else cfgmod.get_rag(cfg)
    retriever = None
    if rag_cfg:
        try:
            retriever = Retriever(rag_cfg)
        except Exception as e:
            print(f"RAG unavailable, continuing without context: {e}")
            retriever = None

    questions = load_questions(run["questions_path"])
    Path(run["raw_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(run["graded_path"]).parent.mkdir(parents=True, exist_ok=True)

    def work(q, responder):
        try:
            reviewer = cfgmod.get_reviewer_for(cfg, responder["model"])
            hits = []
            if retriever:
                try:
                    hits = retriever.retrieve(q["question"])
                except Exception as e:
                    print(f"RAG retrieve failed for {q['id']}, continuing without context: {e}")
            context = format_context(hits) if hits else ""

            draft = ask(responder, prompts.responder_messages(q["question"], context))
            revised = ask(reviewer, prompts.reviewer_messages(q["question"], draft, context))
            judge_text = ask(judge_cfg, prompts.judge_messages(q["question"], q["reference_answer"], revised), json_mode=True)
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
                "correct": int(score >= threshold),
                "rag_enabled": int(bool(hits)),
                "context": context,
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
                "judge": judge_cfg["model"],
                "draft": "",
                "final": "",
                "score": -1.0,
                "rationale": f"ERROR: {e}",
                "correct": 0,
                "rag_enabled": 0,
                "context": "",
            }

    tasks = [(q, r) for q in questions for r in responders]
    with ThreadPoolExecutor(max_workers=8) as ex:
        graded_rows = list(ex.map(lambda t: work(*t), tasks))

    with open(run["raw_path"], "w", encoding="utf-8") as raw_file:
        for rec in graded_rows:
            raw_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if retriever:
        retriever.close()

    with open(run["graded_path"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(graded_rows[0].keys()))
        w.writeheader()
        w.writerows(graded_rows)


if __name__ == "__main__":
    main()
