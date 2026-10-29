# LLM Council

> Work in progress.

Ask ESC cardiology questions to multiple LLMs with responder, reviewer, judge roles, replicating the Michaella et al. RAG experiment.

## Layout

- `config.yaml` - models, reviewer mapping, run paths, RAG settings
- `questions.csv` / `questions.json` - 38 ESC Q&As (id, category, question, reference_answer)
- `mcq.csv` / `mcq.json` - 1,126 MCQs from CATHSAP/ACCSAP (828 flagged usable: no images/video)
- `src/pipeline.py` - `--mode esc` (responder/reviewer/judge) or `--mode mcq` (letter answer, exact match)
- `src/retrieval.py` - Qdrant top-k retrieval for RAG context
- `src/analysis.py` - accuracy and score summary (ESC mode)
- `scripts/parse_mcq.py` - extract MCQs from the PDF banks and join Excel answer keys
- `scripts/build_rag_index.py` - chunk a guidelines PDF and index it into Qdrant
- `outputs/` - run outputs (gitignored)
- `qdrant_data/` - local Qdrant storage (gitignored)

## Setup

Requires Python 3.12+.

```
python -m venv .venv
.venv\Scripts\activate        # Windows (use `source .venv/bin/activate` on macOS/Linux)
pip install -r requirements.txt
copy .env.example .env        # Windows (use `cp` on macOS/Linux)
```

Add your `OPENROUTER_API_KEY` to `.env` (never commit it). OpenRouter is prepaid: buy credits at openrouter.ai/settings/credits (a card on file alone is not enough) and consider a per-key spending cap at openrouter.ai/settings/keys.

## Run

All commands run from the repo root, with the venv active.

### MCQ experiment (CATHSAP/ACCSAP, 828 usable questions)

Parse the PDF banks + Excel answer keys into `mcq.csv`/`mcq.json` (committed; re-run only if the PDFs change):

```
python scripts/parse_mcq.py
```

Zero-shot run (8 models, letter answers, exact-match grading, ~1.5-2 h, ~$15):

```
python src/pipeline.py --mode mcq
```

Outputs `outputs/mcq_raw.jsonl` + `outputs/mcq_graded.csv` incrementally (each result is flushed to disk as it completes), and prints per-model accuracy and latency. Use `--limit N` for a quick smoke test.

If a run is interrupted (out of credits, Ctrl+C, network), top up and continue without re-paying for completed calls:

```
python src/pipeline.py --mode mcq --resume
```

`--resume` skips (question, model) pairs that already succeeded in the output file and retries the rest. Without it, the output files are overwritten.

### ESC pilot (38 open-ended questions)

1. RAG index. Download the full 2020 ESC NSTE-ACS guidelines PDF (Collet et al.), save it as `guidelines.pdf` next to `config.yaml`, then:

```
python scripts/build_rag_index.py --pdf guidelines.pdf --collection esc-guidelines --query "type 2 MI tachycardia"
```

This chunks (~500 tokens, paper-matching `all-MiniLM-L6-v2` embeddings, fully local) and stores in `./qdrant_data`. The `--query` check should return relevant chunks. Skip this if running `--no-rag`.

2. Pipeline (responder -> reviewer -> judge, ~10-15 min):

```
python src/pipeline.py --mode esc [--no-rag]
```

`--no-rag` runs plain zero-shot without guideline context.

3. Analysis:

```
python src/analysis.py --graded outputs/graded.csv
```

## Config

Each entry in `responders`, `reviewers`, `judge` is an object with `model`, `temperature`, `max_tokens`. Missing values fall back to `defaults`. `reviewer_map` picks the reviewer per responder; mapping a model to itself allows self-review.

`rag.enabled: true` injects top-5 retrieved chunks into responder and reviewer prompts. `--no-rag` or removing the `rag` block runs plain zero-shot.

Fill-ins in `config.yaml`: `rag.pdf` (path to the guidelines file), `rag.collection` (must match the `--collection` used at index time). Qdrant always runs local from `rag.qdrant_path`, no server needed.

All models are served through OpenRouter (one `OPENROUTER_API_KEY` in `.env`, LiteLLM `openrouter/` prefix): claude-opus-5.5, claude-sonnet-5.5, claude-haiku-5.5, gpt-6.1-sol, gpt-6.1-terra, gpt-6-luna, gemini-3.8-flash, gemini-3.5-flash-lite. Reasoning models (opus-5.5, sonnet-5.5, gpt-6.1-terra, gemini-3.8-flash) need `max_tokens >= 512` — defaults already sets 1024.

## Flow

1. Responder answers question (+ guideline context if RAG on)
2. Reviewer critiques draft (+ same context) and revises
3. Judge compares final answer to reference, returns score 0-1, correct if >= threshold (0.5, as in the paper)

## TODO

- [x] Parse all 38 ESC questions into questions.csv/json
- [x] Wire RAG retrieval into responder/reviewer prompts
- [x] End-to-end ESC smoke test (full 38-Q run complete)
- [ ] Download guidelines.pdf and build the real esc-guidelines index (RAG off until then)
- [x] Finalize model list (8 OpenRouter models, all verified)
- [x] Parse MCQ banks (1,126 questions, 828 usable)
- [x] MCQ mode in pipeline (letter answers, exact-match grading)
- [ ] Full zero-shot MCQ run (experiment A)
- [ ] MCQ analysis + paper figures
- [ ] RAG arm (experiment B) and council arm (experiment C)
