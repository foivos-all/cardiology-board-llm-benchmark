# LLMs on cardiology board questions: accuracy, cost, reproducibility and retrieval

Code for a study of 23 multimodal language models answering 1,033
multiple-choice questions from two cardiology board-preparation banks, ACCSAP
(general cardiology) and CATHSAP (interventional cardiology), including 208
questions with figures. It measures:

- **accuracy**, overall and by bank, module and question type (text vs figure)
- **cost**: cost per correct answer, the cost-accuracy frontier, and the cost of each extra correct answer
- **response time** per question
- **reproducibility**: two identical runs on different days
- **retrieval (RAG)**: whether adding passages from an open-access corpus is worth its cost

The repository holds the code only. The question banks are not included: put
the ACCSAP and CATHSAP PDFs and answer keys in `data/ACCSAP` and `data/CATHSAP`.
Everything else is produced by the commands below.

## Setup

Requires Python 3.14 (the study used 3.14.6).

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # then paste an OpenRouter API key into .env
set -a && . ./.env && set +a  # load the key into the shell before running
```

All models are called through [OpenRouter](https://openrouter.ai). Each model is
pinned to one provider in `config.yaml`, with no fallback to others. Requests ask
providers not to train on the data (`data_collection: deny`). DeepSeek is the
exception (`allow`), because its only provider does not offer that. Running
DeepSeek also requires the OpenRouter account setting "Allow paid endpoints that
train on request data" (Settings → Privacy).

## Running the study

```bash
# 1. Questions: put the bank PDFs and answer keys in data/ACCSAP and data/CATHSAP
.venv/bin/python scripts/parse_mcq.py               # -> mcq.json, data/images/

# 2. Retrieval corpus and index (free; needed only for the RAG run)
.venv/bin/python scripts/fetch_open_corpus.py --per-topic 8 --max-total 220
.venv/bin/python scripts/build_rag_index.py --pdf-dir corpus/open --collection open-guidelines

# 3. Model runs (paid; about $180 per run for all 23 models, about $315 for RAG)
.venv/bin/python src/pipeline.py --tag pilot --sample 4   # 4-question check first
.venv/bin/python src/pipeline.py --tag run1
.venv/bin/python src/pipeline.py --tag run2               # on a different day
.venv/bin/python src/pipeline.py --tag rag --rag

# 4. Analysis and figures (free; no API calls)
.venv/bin/python scripts/export_csv.py
.venv/bin/python scripts/analyze_accuracy.py --tag run1
.venv/bin/python scripts/analyze_cost.py --tag run1
.venv/bin/python scripts/analyze_reproducibility.py    # run1 vs run2
.venv/bin/python scripts/analyze_rag.py                # rag vs run1
.venv/bin/python scripts/make_figures.py               # -> figures/paper/
```

The corpus is built from live Europe PMC searches, so a rebuild at a later date
may return a somewhat different set of articles.

### Running and resuming
- `outputs/<tag>/responses.jsonl` is the checkpoint: one line per call, written
  as each call finishes. **Re-running the same command skips questions already
  answered and retries only the failed ones**, so an interrupted run (Ctrl+C, a
  closed laptop, a crash) just continues.
- `--status` shows progress, failures and spend without making calls.
- `--dry-run` prints the plan and one example request.
- `--max-spend N` stops starting new calls after N dollars.
- `--models deepseek` runs only the models whose slug contains that text. This
  is how a model can be added to an existing run.
- Calls are made 8 at a time per model, with all models in parallel. Rate limits
  and server errors are retried up to 6 times with backoff. Running out of
  credit (HTTP 402) stops the run.
- Passages for the RAG run are retrieved once and cached in
  `outputs/rag/contexts.jsonl`, so every model sees the same passages.

## Layout

| Path | What it does |
|---|---|
| `config.yaml` | Models and their providers, request settings, retrieval settings |
| `src/pipeline.py` | Asks every model every question; records the answer, tokens, cost and timings |
| `src/prompts.py` | The single prompt (question, options, figures, optional passages) |
| `src/retrieval.py` | Hybrid retrieval (dense + BM25, reciprocal rank fusion) over Qdrant |
| `src/config.py` | Loads `config.yaml` |
| `src/study.py` | Shared analysis helpers: model names, colours, Wilson CI, McNemar, Holm, module names |
| `src/plotstyle.py` | Figure style |
| `scripts/parse_mcq.py` | Extracts questions, options, answer keys and figures from the bank PDFs |
| `scripts/fetch_open_corpus.py` | Builds the CC BY corpus (Europe PMC search, PubMed Central full text) |
| `scripts/build_rag_index.py` | Chunks, embeds and indexes the corpus |
| `scripts/export_csv.py` | Raw records → `outputs/<tag>/results.csv` and `outputs/results_all.csv` |
| `scripts/analyze_accuracy.py` | Accuracy, subgroups, pairwise tests, leading group |
| `scripts/analyze_cost.py` | Cost per correct answer, frontier, value vs the cheapest leading model, times, tokens |
| `scripts/analyze_reproducibility.py` | Run-to-run change, flips, kappa, rank correlation |
| `scripts/analyze_rag.py` | RAG vs no RAG, extra cost, passage relevance, frequently retrieved passages |
| `scripts/make_figures.py` | The summary figures |

## Outputs

| Path | Contents |
|---|---|
| `outputs/<tag>/responses.jsonl` | Every call, with the full reply |
| `outputs/<tag>/invocations.jsonl` | Each start and finish of the command |
| `outputs/<tag>/results.csv` | One row per model and question |
| `analysis/<arm>/*.csv` | Result tables for each arm (run1, reproducibility, rag) |
| `figures/<arm>/` | Figures from each analysis script |
| `figures/paper/` | Summary figures, as PNG (300 dpi) and PDF |
