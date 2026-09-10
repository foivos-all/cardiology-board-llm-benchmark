import argparse
import csv
import json
from pathlib import Path

from dotenv import load_dotenv
import litellm

import config as cfgmod
import prompts

load_dotenv()


def ask(model_cfg, messages):
    resp = litellm.completion(
        model=model_cfg["model"],
        messages=messages,
        temperature=model_cfg["temperature"],
        max_tokens=model_cfg["max_tokens"],
    )
    return resp.choices[0].message.content.strip()


def parse_judge(text):
    try:
        data = json.loads(text)
        return float(data["score"]), str(data.get("rationale", ""))
    except Exception:
        return 0.0, text[:500]


def load_questions(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    responders = cfgmod.get_responders(cfg)
    judge_cfg = cfgmod.get_judge(cfg)
    run = cfg["run"]
    threshold = run.get("similarity_threshold", 0.5)

    questions = load_questions(run["questions_path"])
    Path(run["raw_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(run["graded_path"]).parent.mkdir(parents=True, exist_ok=True)

    raw_file = open(run["raw_path"], "w", encoding="utf-8")
    graded_rows = []

    for q in questions:
        for responder in responders:
            reviewer = cfgmod.get_reviewer_for(cfg, responder["model"])

            draft = ask(responder, prompts.responder_messages(q["question"]))
            revised = ask(reviewer, prompts.reviewer_messages(q["question"], draft))
            judge_text = ask(judge_cfg, prompts.judge_messages(q["question"], q["reference_answer"], revised))
            score, rationale = parse_judge(judge_text)

            record = {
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
            }
            raw_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            graded_rows.append(record)

    raw_file.close()

    with open(run["graded_path"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(graded_rows[0].keys()))
        w.writeheader()
        w.writerows(graded_rows)


if __name__ == "__main__":
    main()
