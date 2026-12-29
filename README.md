# claimsqa — CLAIMS experiments

A reproduction framework for the CLAIMS paper (`docs/2026.acl-long.743.pdf`). It runs the
baselines and both CLAIMS variants on PubMedQA*, MedQA-US and MMLU-Med:

| Arm | Method | What it does |
|---|---|---|
| B0 | `no_retrieval` | Answers the question without any context |
| B1 | `flat_rag` | Reranks the retrieved chunks and keeps the top 5 |
| B2 | `claim_rag` | Keeps the top 30 claims, ranked by relevance, without a graph |
| P0 | `claims` with `preset: P0` | Faithful CLAIMS: UPGMA entity matching and the paper's root selector |
| P | `claims` with `preset: P` | Simplified CLAIMS: exact-string entity matching and top-k roots |

It also runs Experiments 1–4 (`configs/experiments/`). The design is in
`specs/001-claims-experiment-framework/`; the reduced scope actually run (300 questions per
dataset, textbooks + PubMed, Exp 2–4 with P0 and P, Exp 4 as the latency experiment) is in
[docs/experiment-scope.md](docs/experiment-scope.md).

## Local (CPU) checks

```bash
pip install -e ".[dev]"
pytest                      # unit + integration tests with fake models and a tiny corpus
python -m claimsqa list-methods
python -m claimsqa run --config configs/experiments/exp1.yaml --dry-run   # needs data/datasets
```

## Kaggle

Step-by-step instructions for the lead and each member: [docs/kaggle-guide.md](docs/kaggle-guide.md).

1. Code and data go into one private dataset, `claimsqa`. Put the 18 English MedQA textbooks in
   `data/MedQA-textbooks/data_clean/textbooks/en/` (they can't be downloaded automatically), then
   run `python scripts/package_kaggle.py` and upload `dist/claimsqa-kaggle.zip` as the dataset.
   Kaggle unzips it and keeps the folders. The zip leaves out `.venv`, caches, runs and macOS files.
   Keep it private: the textbooks and the paper PDF are not ours to redistribute.
2. Open `notebooks/kaggle_run.ipynb` on a **GPU T4 x2** session. The first cell runs
   `scripts/install_kaggle.sh`, which builds a separate **Python 3.11 environment** in
   `/tmp/claimsqa-env` with the exact versions in `requirements-kaggle.lock` (vLLM 0.6.3 + torch
   2.4, the vLLM line that supports T4; spaCy 3.7 for SciSpaCy), then checks the imports and GPUs.
   Kaggle's own Python (3.13) has no packages for these versions, so every command runs with
   `/tmp/claimsqa-env/bin/python`. `scripts/pack_env.sh` saves the environment as the optional
   `claimsqa-env` dataset for faster or offline sessions.
   Add two Kaggle secrets (Add-ons > Secrets, then attach them to the notebook):
   - `HF_TOKEN`: your Hugging Face token. Every model and dataset download uses it
     (`--hf-secret NAME` for another name). Without it, downloads are anonymous.
   - `GLKB_API_KEY`: the GLKB API key for PubMed retrieval (`--glkb-secret NAME`). It is sent
     only to the GLKB host, never to NCBI. The default is an `Authorization: Bearer <key>`
     header; change `pubmed.api_key_header`, `api_key_prefix` or `api_key_param` in
     `configs/base.yaml` if GLKB expects it differently. `probe-pubmed` shows whether the key is
     set and whether GLKB accepts it.

   Secret values are never logged or written to any output file, and they are not part of the
   config, so config hashes don't depend on them.
3. Prepare the data once: set `PREPARE = True` in the notebook and commit a GPU session with
   internet on (step-by-step: `docs/kaggle-guide.md`, Part 1). It runs, on a writable copy of
   `data/`, `prepare-data` (questions + the 500-question samples), `build-corpus --download`
   (Wikipedia from HF, StatPearls from NCBI, textbooks from `data/MedQA-textbooks`),
   `probe-pubmed` and `prefetch-pubmed` (stops with exit code 3 before the 12-hour limit; run again
   to continue). Publish the output as the dataset `claimsqa-prepared`. The notebook runs every
   command with the 3.11 environment's Python through its `cli(...)` helper; Kaggle's own Python
   can't import claimsqa's dependencies.

   The decided scope searches only the MedQA textbooks and PubMed (corpus level `TP`; Simple
   Wikipedia and StatPearls are built by `prepare-data` but not used; docs/experiment-scope.md).

   How each corpus is processed (paper App. A.1; all splitting uses LlamaIndex itself):

   | Corpus | Source | Chunking | Retrieval (3 results per source) |
   |---|---|---|---|
   | Simple Wikipedia | HF `wikimedia/wikipedia` `20231101.simple` | SentenceSplitter(1000, 200) | BM25 |
   | Medical textbooks | the 18 English MedQA textbooks (`data_clean/textbooks/en/*.txt` from the MedQA release; attach them as a dataset, they can't be downloaded automatically) | SentenceSplitter(1000, 200) | BM25 + bge-large dense, fused with RRF |
   | StatPearls | NCBI Bookshelf dump `statpearls_NBK430685.tar.gz`, streamed | MedRAG's hierarchical `statpearls.py` (ported) | BM25 + dense + RRF |
   | PubMed / PMC | GLKB API (top 3 articles); BioC full text when the article is in PMC | full text: semantic chunking (95th percentile, sentence by sentence); otherwise the abstract | GLKB dense search for articles; then their chunks pooled, BM25 + dense + RRF, top 6 |

   Every chunk then gets special characters removed and a final SentenceSplitter pass to at most
   1,024 tokens. Each retriever returns its top 20; for textbooks and StatPearls the BM25 and dense
   lists are fused with RRF; each local source then keeps its top 3 chunks. PubMed keeps the 6
   best chunks of its 3 articles (reduced scope; `pubmed.top_chunks: null` keeps every chunk, as
   in the paper). Dense queries get bge's query instruction, as LlamaIndex's
   HuggingFaceEmbedding adds it. Chunks are not de-duplicated across sources; entities are,
   across every claim from every retrieved chunk of every source.

   Optional, but saves the model download in every session: set `DOWNLOAD_MODELS` in the
   notebook to save models and publish them as datasets (two sessions, because of Kaggle's 20 GB
   output limit): `mistral-7b-instruct-v0.1,bge-large-en-v1.5,bge-reranker-v2-gemma` →
   `claimsqa-models-main`, then `biomistral-7b` → `claimsqa-models-exp2` (Exp 2 only).

   Attach those datasets to later notebooks. Any folder under `/kaggle/input` that contains
   `claimsqa_model.json` is used in place of the Hub download (or pass `--models-dir`). The run
   manifest records `"source": "local"` and the commit hash from download time. Configs are
   unchanged, so members with and without the local copies can still be merged.
4. Each member sets `MEMBER` in the notebook and runs `plans/<member>.json` (plan id
   `team4-v4`; every question of every experiment belongs to exactly one member).
   - Exp 1–3 work on 3 questions at a time (`--parallel`, default 3 on GPU) and merge their LLM
     calls into shared vLLM batches. Exp 4 (`strict_latency: true`) runs one question at a time
     with warmed-up models and its own cache, and records each stage's own compute time.
   - A progress line after every question (count, ETA, budget left, running accuracy), and a line
     per stage of P0 and P, appear in the version's Logs tab and in `runs/logs/<run id>.log`.
   - Sessions stop with exit code 3 before the 12-hour limit.
   - Save the session's output, then attach it as input in the next session (the notebook resumes from the newest one automatically).
5. Attach the four members' final output datasets and set `MERGE = True`: the notebook picks each
   member's newest dataset, runs `merge`, then `report` for each experiment (`"partial"` for a
   report before everyone has finished).

## Commands

All commands go through `main(argv)`. From a shell, use `python -m claimsqa ...`.

| Command | Purpose |
|---|---|
| `run --config X` / `run --plan P` | Run an experiment config or a team work plan (resumable) |
| `status`, `report [--partial]` | Show progress; score a run and write the report |
| `trace --qid Q`, `diff --arms A,B` | Show one question's full trace; list where two arms disagree |
| `plan-split`, `merge` | Write the team plans (checked: no overlap, full coverage); combine the members' runs |
| `prepare-data`, `build-corpus`, `prefetch-pubmed`, `probe-pubmed` | Prepare datasets, corpora and PubMed results |
| `list-methods` | Show the registered methods and their settings |

Exit codes: 0 done, 1 error, 2 invalid config/plan/hardware, 3 stopped by budget (resume), 4
PubMed probe failed.

## Output files

Everything is plain text (JSON / JSON Lines / CSV / Markdown); there is no database.

| File | Contents |
|---|---|
| `runs/<run_id>/records.jsonl` | One line per answer: question, ordering, arm, prompt, raw output, parsed option, latency, flags, status. No gold labels. |
| `runs/<run_id>/scored.jsonl` | Written by `report`: each record plus `"correct": true/false` against the ground truth |
| `runs/<run_id>/report/` | `summary.md`, `accuracy.csv`, `latency.csv`, `winloss_*.csv`, `p0_vs_p.csv`, `report.json`; for Exp 4 also `latency_stages.csv` |
| `runs/cache/`, `runs/cache-exp4_roots/` | Cached LLM calls, reranks and summaries (shared; Exp 4's own, read-only for other runs) |
| `runs/<run_id>/artifacts/<arm>/<qid>__<ordering>.json` | Retrieval hits, claims, triples, entities, graph, roots, summaries for one question |
| `runs/<run_id>/contexts.jsonl` | The context each arm built (reused by the answer phase) |
| `runs/<run_id>/manifest.json` | Config, models and revisions, corpus versions, deviations, sessions |
| `runs/cache/<stage>.jsonl` | Cached model outputs (`gen`, `rerank`, `root_summary`, `retrieval`), safe to delete |
| `pubmed_store.jsonl` | Prepared queries and PubMed results per (question, ordering) |
| `data/corpora/<source>/chunks.jsonl` | Corpus chunks; BM25/FAISS indexes next to it are binary |

## Adding a method

See [docs/adding-a-method.md](docs/adding-a-method.md). Short version: drop a module into
`src/claimsqa/methods/` (or pass `--plugins path.py`) and add an arm to a config.
