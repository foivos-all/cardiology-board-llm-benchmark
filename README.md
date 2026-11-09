# LLM Council

> Work in progress.

Ask ESC cardiology questions to multiple LLMs with responder, reviewer, judge roles, replicating the Michaella et al. RAG experiment.

## Layout

- `config.yaml` - models, reviewer mapping, run paths, RAG settings
- `questions.csv` / `questions.json` - 38 ESC Q&As (id, category, question, reference_answer)
- `mcq.csv` / `mcq.json` - 1,126 MCQs from CATHSAP/ACCSAP (828 flagged usable: no images/video)
- `src/pipeline.py` - `--mode esc` (responder/reviewer/judge), `--mode mcq` (letter answer, exact match), `--mode council` (cross-family review + external judge) or `--mode jev` (decision-model comparator)
- `src/jev.py` - thin client for the OpenRouter Decisions API (Jev 1.14), separate from the chat/litellm path
- `src/retrieval.py` - Qdrant top-k retrieval for RAG context
- `src/analysis.py` - accuracy and score summary (ESC mode)
- `src/mcq_analysis.py` - single-model MCQ accuracy, Wilson CIs, per-module heatmap
- `src/council_analysis.py` - council vs best single / majority / judge-only / oracle, stratified split, McNemar, review-flip rates, figures
- `scripts/parse_mcq.py` - extract MCQs from the PDF banks and join Excel answer keys
- `scripts/build_rag_index.py` - chunk a guidelines PDF and index it into Qdrant
- `scripts/build_report_docx.py` - build `council_report.docx` from the baseline `.docx` plus the retrieval arm
- `reports/` - write-ups: baseline (`council_baseline.md`, `.docx`, `.pdf`), retrieval arm (`rag_full.md`), combined report (`council_report.docx`)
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

Zero-shot run (8 models, letter answers, exact-match grading; actual: ~1.5 h, ~$8.20):

```
python src/pipeline.py --mode mcq
```

Outputs `outputs/mcq_raw.jsonl` + `outputs/mcq_graded.csv` incrementally (each result is flushed to disk as it completes), and prints per-model accuracy and latency. Use `--limit N` for a quick smoke test.

If a run is interrupted (out of credits, Ctrl+C, network), top up and continue without re-paying for completed calls:

```
python src/pipeline.py --mode mcq --resume
```

`--resume` skips (question, model) pairs that already succeeded in the output file and retries the rest. Without it, the output files are overwritten.

Re-query replies whose letter could not be parsed (counted as `pred="?"`):

```
python src/pipeline.py --mode mcq --redo-bad
```

### Council arm (review + judge)

Reuses the drafts in `outputs/mcq_graded.csv` (no re-drafting), adds 8 cross-family reviews per question and a judge outside the panel (`openrouter/x-ai/grok-4.7`):

```
python src/pipeline.py --mode council
```

Outputs `outputs/mcq_council.csv` — revised answers, judge decision, and the control arm (same judge, raw drafts, no review). ~$44, ~45 min.

### Jev arm (decision-model floor)

Jev 1.14 (`typesafe/jev-1.14`) answers through the Decisions API rather than chat completions, so it bypasses LiteLLM:

```
python src/pipeline.py --mode jev
```

Outputs `outputs/mcq_jev.csv` — chosen letter, confidence, per-option probabilities, cost. The full bank costs about $0.02 and runs in about a minute. It cannot review drafts or write rationales, so it is used only as a zero-shot comparator.

### Analysis

```
python src/mcq_analysis.py        # outputs/mcq_summary.csv + single-model figures
python src/council_analysis.py    # outputs/council_summary.csv + council figures (includes Jev)
```

Figures land in `outputs/figures/` (PNG + PDF at 300 dpi), and the write-up with the current numbers is in `reports/council_baseline.md`.

### Open-ended pilot (38 ESC-derived questions)

These questions are framed against ESC recommendations, so any RAG index for them must not contain ESC guideline text: the ESC reserves all rights to license its guidelines for use in AI/ML systems and requires a formal licence agreement, and the ACC/AHA guidelines are not open access. Use the CC BY corpus instead.

1. RAG index over the open corpus:

```
python scripts/build_rag_index.py --pdf-dir corpus/open --collection open-guidelines --query "type 2 MI tachycardia"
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

### RAG pilot (MCQ bank, 3 models)

The corpus is built only from open-licensed material — Europe PMC articles under plain CC BY. No ESC or ACC/AHA guideline text is included: the ESC reserves AI/LLM rights over its guidelines and requires a formal licence, and the ACC/AHA guidelines are not open access.

Build the corpus (26 cardiology topics mapped to the question-bank modules; re-running resumes and re-verifies files already on disk):

```
python scripts/fetch_open_corpus.py --per-topic 8 --max-total 220
```

Each article's licence is checked twice — the search filter and the XML itself — and only plain CC BY is kept. `corpus/open/_manifest.json` and `_sources.csv` record the title, journal, year, DOI and licence of every file, and the indexer indexes **only** files listed in the manifest.

Build the index:

```
python scripts/build_rag_index.py --pdf-dir corpus/open --collection open-guidelines --query "type 2 MI tachycardia"
```

Two details matter for retrieval quality. The embedding model is `BAAI/bge-small-en-v1.5`, which has a 512-token window, so a 2,000-character chunk is embedded in full — `all-MiniLM-L6-v2` truncates at 256 tokens and silently drops about half of every chunk. Contributor/affiliation blocks are filtered out before indexing, since they match clinical questions without containing clinical content.

Check retrieval on real pilot items before running the pilot:

```
python scripts/check_retrieval.py --n 12
```

Pick the stratified pilot set (all 12 all-model-wrong items, all 178 contested items, 100 sampled unanimous, seed 42). Only needed for a reduced pilot; the full run below ignores it:

```
python scripts/select_pilot.py
```

Run the full RAG arms (all 8 models, all items). `--tag ragfull` writes `*_ragfull` files so the baseline is untouched:

```
python src/pipeline.py --mode mcq --rag --tag ragfull
python src/pipeline.py --mode council --rag --tag ragfull
```

The council arm reads its drafts from the tagged MCQ run and writes `outputs/mcq_council_ragfull.csv`, so the MCQ arm must finish first. Reviewers receive retrieved context; the judge does not, because judging between reviews while holding the same passages would let it re-derive the answer instead of weighing the arguments.

For a reduced run, `--models opus,sol` and `--ids-file outputs/pilot_ids.txt` restrict the panel and items.

Compare against the baseline (paired, exact McNemar, by model, module and arm):

```
python scripts/compare_rag.py
```

Estimate a run's cost before starting it, using live OpenRouter prices and measured token counts:

```
python scripts/estimate_cost.py
```

## Config

Each entry in `responders`, `reviewers`, `judge` is an object with `model`, `temperature`, `max_tokens`. Missing values fall back to `defaults`. `reviewer_map` picks the reviewer per responder; mapping a model to itself allows self-review. The judge is deliberately **outside** the panel (`x-ai/grok-4.7`) so it never scores its own answer; reviewer `max_tokens` is 512 because only one sentence plus a final letter is requested.

Run paths live under `run:` — `mcq_path` (questions), `mcq_graded_path` (drafts), `mcq_council_path` (council results), `mcq_jev_path` (decision-model results); the Jev model is set under `jev.model`.

`rag.enabled: true` injects top-5 retrieved chunks into responder and reviewer prompts. `--no-rag` or removing the `rag` block runs plain zero-shot.

Fill-ins in `config.yaml`: `rag.pdf` (path to the guidelines file), `rag.collection` (must match the `--collection` used at index time). Qdrant always runs local from `rag.qdrant_path`, no server needed.

All models are served through OpenRouter (one `OPENROUTER_API_KEY` in `.env`, LiteLLM `openrouter/` prefix): claude-opus-5.5, claude-sonnet-5.5, claude-haiku-5.5, gpt-6.1-sol, gpt-6.1-terra, gpt-6-luna, gemini-3.8-flash, gemini-3.5-flash-lite. Reasoning models (opus-5.5, sonnet-5.5, gpt-6.1-terra, gemini-3.8-flash) need `max_tokens >= 512` — defaults already sets 1024.

## Flow

1. Responder answers question (+ guideline context if RAG on)
2. Reviewer critiques draft (+ same context) and revises
3. Judge compares final answer to reference, returns score 0-1, correct if >= threshold (0.5, as in the paper)

In MCQ and council modes step 3 differs: there is no reference answer in the judge prompt. The judge picks one of the eight anonymous revisions (control arm: the eight raw drafts) and grading is exact letter match against the published key, done offline.

## TODO

- [x] Parse all 38 ESC questions into questions.csv/json
- [x] Wire RAG retrieval into responder/reviewer prompts
- [x] End-to-end ESC smoke test (full 38-Q run complete)
- [x] Jev 1.14 zero-shot comparator (78.1%, ECE 7.2%, $0.02 per full run)
- [ ] Build a guideline corpus (external ESC/ACC PDFs, not the module banks) for a RAG pilot
- [x] Finalize model list (8 OpenRouter models, all verified)
- [x] Parse MCQ banks (1,126 questions, 828 usable)
- [x] MCQ mode in pipeline (letter answers, exact-match grading)
- [x] Full zero-shot MCQ run (experiment A, 6,624 calls, ~$8.20)
- [x] MCQ analysis + paper figures
- [x] Council arm (experiment C): 96.2% vs 95.7% best single, +3.3 pts on contested items
- [x] Baseline report (`reports/council_baseline.md` / `.docx` / `.pdf`)
- [ ] RAG arm (experiment B) — needs `guidelines.pdf` and a built index
- [ ] Self-consistency baseline and calibration run
