# LLM Council

> Work in progress.

Ask ESC cardiology questions to multiple LLMs with responder, reviewer, judge roles, replicating the Michaella et al. RAG experiment.

## Layout

- `config.yaml` - models, reviewer mapping, run paths, RAG settings
- `questions.csv` / `questions.json` - 38 Q&As (id, category, question, reference_answer)
- `src/pipeline.py` - responder, reviewer, judge loop
- `src/retrieval.py` - Qdrant top-k retrieval for RAG context
- `src/analysis.py` - accuracy and score summary
- `scripts/build_rag_index.py` - chunk a guidelines PDF and index it into Qdrant
- `outputs/` - raw.jsonl and graded.csv (gitignored)
- `qdrant_data/` - local Qdrant storage (gitignored)

## Setup

```
pip install -r requirements.txt
copy .env.example .env
```

Add API keys to `.env` (never commit it). Set model names in `config.yaml` accordingly.

## Run everything

All commands run from the repo root.

1. RAG index. Download the full 2020 ESC NSTE-ACS guidelines PDF (Collet et al.), save it as `guidelines.pdf` next to `config.yaml`, then:

```
python scripts/build_rag_index.py --pdf guidelines.pdf --collection esc-guidelines --query "type 2 MI tachycardia"
```

This chunks (~500 tokens, paper-matching `all-MiniLM-L6-v2` embeddings, fully local) and stores in `./qdrant_data`. The `--query` check should return relevant chunks. Skip this if running `--no-rag`.

2. Pipeline:

```
python src/pipeline.py --config config.yaml [--no-rag]
```

`--no-rag` runs plain zero-shot without guideline context.

3. Analysis:

```
python src/analysis.py --graded outputs/graded.csv
```

## Config

Each entry in `responders`, `reviewers`, `judge` is an object with `model`, `temperature`, `max_tokens`. Missing values fall back to `defaults`. `reviewer_map` picks the reviewer per responder; mapping a model to itself allows self-review.

`rag.enabled: true` injects top-5 retrieved chunks into responder and reviewer prompts. `--no-rag` or removing the `rag` block runs plain zero-shot.

Fill-ins in `config.yaml`: responder/reviewer/judge `model` strings (LiteLLM format, e.g. `gemini/gemini-3.5-flash-lite`), `rag.pdf` (path to the guidelines file), `rag.collection` (must match the `--collection` used at index time). Qdrant always runs local from `rag.qdrant_path`, no server needed.

## Flow

1. Responder answers question (+ guideline context if RAG on)
2. Reviewer critiques draft (+ same context) and revises
3. Judge compares final answer to reference, returns score 0-1, correct if >= threshold (0.5, as in the paper)

## TODO

- [x] Parse all 38 questions into questions.csv/json
- [x] Wire RAG retrieval into responder/reviewer prompts
- [x] End-to-end smoke test (single-model, structured judge output)
- [ ] Download guidelines.pdf and build the real esc-guidelines index (current index is questions.pdf placeholder only, leaks answers)
- [ ] Finalize model list (config still names paid GPT/Claude)
- [ ] Full 38-question run
- [ ] Iterate on responder, reviewer, judge prompts
- [ ] Add retries, caching, and failure logging
