# LLM Council

> Work in progress.

Ask ESC cardiology questions to multiple LLMs with responder, reviewer, judge roles.

## Layout

- `config.yaml` - models and run paths
- `questions.csv` - id,category,question,reference_answer,source_section
- `src/pipeline.py` - responder, reviewer, judge loop
- `src/analysis.py` - accuracy and score summary
- `outputs/` - raw.jsonl and graded.csv

## Setup

```
pip install -r requirements.txt
copy .env.example .env
```

## Use

```
cd src
python pipeline.py --config ../config.yaml
python analysis.py --graded ../outputs/graded.csv
```

## Config

Each entry in `responders`, `reviewers`, `judge` is an object with `model`, `temperature`, `max_tokens`. Missing values fall back to `defaults`. `reviewer_map` forces cross-model review.

## Flow

1. Responder answers question
2. Different-model reviewer critiques and revises
3. Judge compares final answer to reference, returns score 0-1, correct if >= threshold

## TODO

- [ ] Parse all 38 questions from questions.pdf into questions.csv
- [ ] Secure API keys (.env, no commits, rotation)
- [ ] Iterate on responder, reviewer, judge prompts
- [ ] Finalize model list and costs
- [ ] Add retries, caching, and failure logging
