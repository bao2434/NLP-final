# Implementation Plan: CLAIMS Experiment Framework

**Branch**: `001-claims-experiment-framework` | **Date**: 2026-12-09 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-claims-experiment-framework/spec.md`

## Summary

Build a Python package (`claimsqa`) that reproduces the CLAIMS biomedical QA pipeline (`P_0`
faithful, `P` simplified) plus baselines B0–B2, and runs Experiments 1–4 from
`docs/CLAIMS_models_methods_experiments.md` on Kaggle T4×2 GPUs. A single `main(argv)` entry point
serves both shell and notebook. Work is split into (question, option-ordering) units, each running
query prep → retrieval → shared extraction → per-arm context → QA, with a content-addressed plain-JSONL
cache and per-record JSONL checkpoints so full-dataset runs span many Kaggle sessions. Methods are
plugins (`@register_method`) consuming a shared, cached `Toolkit`, so RAPTOR or other methods are
added as single new files. Generative models run 4-bit AWQ under vLLM (recorded deviation).

## Technical Context

**Language/Version**: Python 3.11 (Kaggle image)

**Primary Dependencies**: vLLM (AWQ, offline API), transformers, lm-format-enforcer,
sentence-transformers (bge-large-en-v1.5), FlagEmbedding (bge-reranker-v2-gemma), scispacy +
`en_core_sci_scibert`, llama-index-core (SentenceSplitter, BM25Retriever) + bm25s, faiss-cpu,
scikit-learn (KMeans), scipy (average-linkage), networkx, pydantic v2, PyYAML, httpx, pandas.

**Storage**: Plain, human-readable files only (no database) — JSONL prediction records, JSON
artifacts/manifests, JSONL cache (`cache/{stage}.jsonl`), JSONL contexts and PubMed store
(`pubmed_store.jsonl`), corpus chunks as `chunks.jsonl` + byte offsets; only the BM25/FAISS
indexes and embeddings are binary.

**Testing**: pytest (unit + CPU integration with fake models); GPU smoke config on Kaggle.

**Target Platform**: Kaggle notebooks, Linux, 2× T4 16 GB, 12 h sessions; also local Linux/Windows
for CPU tests.

**Project Type**: Python library + CLI (research experiment framework).

**Performance Goals**: no time limits are set or tested. CPU smoke (fixtures, fake models) and GPU
smoke (5 questions per dataset = 15, 1 ordering, all arms) must complete end-to-end; `status` and
partial `report` run without loading models.

**Constraints**: 16 GB per GPU; read-only inputs; session time limits (checkpoint after every
record, `--time-budget` clean stop); 20 GB output limit (artifacts compressed, cache shared);
internet only for data prep / PubMed prefetch; greedy decoding, fixed seeds.

**Scale/Scope**: 2,862 test questions × 5 orderings = 14,310 units for Exp 1 × 5 arms; Exp 2–4 on
1,089 MMLU questions. Estimated cost is very large (paper: ~285 s/question for P_0 unquantized);
reuse of cached extraction between P_0/P/B2 and across experiments is essential.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How the design complies | Status |
|---|---|---|
| I. Faithful reproduction, explicit deviation | `claims` method implements every P_0 step with the paper's Prompts 1–8 verbatim (contracts/prompts.md); per-root summarization over the full component, no refill after pruning (R19); paper-unspecified values are named settings (R11); P preset = `exact_norm` matcher (lowercase + whitespace normalization) + `topk` roots with no test summary/rerank/pruning; no Levenshtein anywhere; deviations recorded in `manifest.deviations`: 4-bit AWQ, Qwen3 no-thinking, MIRAGE dataset source, 4 authored prompts, outermost-layer claims not LLM-summarized | PASS |
| II. Controlled comparison | Variant expansion validator enforces single varied factor; all arms in a unit share one `RetrievalResult` and one cached extraction; extra behaviors are independent flags (`prune_overlap`, `test_summary`, `entity_matcher`); team sharding keeps all arms/orderings of a question on one account; `merge` rejects config, prompt and corpus mismatches between accounts and warns on model-revision differences | PASS |
| III. Reproducibility (v1.2.0) | Greedy, fixed seed, model commit hash resolved at load time and recorded in the manifest (pinning optional per constitution v1.2.0; merge warns on differences), frozen hashed config, seeded orderings, content-hashed corpora/indexes, subset files committed | PASS |
| IV. No gold leakage | `Question` type has no answer; `GoldLabel` only in `eval.scoring`; import-boundary unit test; scoring runs after record persisted | PASS |
| V. Provenance & observability | PredictionRecord + MethodOutput artifacts carry all required fields; JSONL; reports/trace/diff derived from records only | PASS |
| VI. Modular, cacheable stages | Stage modules with typed I/O; strategies for matcher/root selector; JSONL content-addressed cache; single `Generator` interface (vLLM/HF/Fake) | PASS |
| VII. Verifiable deterministic logic | Unit tests listed in FR-029; CPU smoke with FakeGenerator; prompts as versioned files `prompts/v1/*.txt` | PASS |
| Tech stack section | All listed models/libraries used; substitutions (AWQ checkpoints, bm25s backend, FAISS) recorded | PASS (deviation recorded) |

**Post-design re-check (after Phase 1)**: PASS — no violations; Complexity Tracking empty.

## Project Structure

### Documentation (this feature)

```text
specs/001-claims-experiment-framework/
├── plan.md              # This file
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/
│   ├── cli.md
│   ├── method-plugin.md
│   ├── experiment-config.md
│   ├── prompts.md
│   └── work-plan.md
└── tasks.md             # Phase 2 output (/speckit-tasks)
```

### Source Code (repository root)

```text
pyproject.toml
configs/
├── base.yaml
├── smoke.yaml
└── experiments/{exp1,exp2,exp3,exp4}.yaml
subsets/                         # committed question-ID lists (smoke, dev)
plans/                           # team work plans: member1.json … member4.json (team4-v1)
src/claimsqa/
├── __main__.py                  # python -m claimsqa → cli.main
├── cli.py                       # argparse; main(argv) -> int; dispatches to cli_commands/
├── cli_commands/                # one module per subcommand group: prepare_data, build_corpus,
│                                #   pubmed, run (run/status/report), methods, analysis, team; dispatches to cli_commands/
├── cli_commands/                # one module per subcommand group: prepare_data, build_corpus,
│                                #   pubmed, run (run/status/report), methods, analysis, team
├── config/                      # pydantic schemas, loader, --set overrides, variant expansion
├── data/                        # datasets (MIRAGE, MMLU val), Question/GoldLabel, orderings, subsets
├── corpora/                     # download, chunking, BM25/FAISS build, corpus manifest, levels
├── retrieval/                   # query_prep (rewrite+HyDE), sources (wiki/hybrid/pubmed), rrf, pubmed_client, store
├── models/                      # Generator (vllm/hf/fake), Embedder, Reranker, NER, registry, tokenizer
├── prompts/v1/*.txt             # paper Prompts 1–8 verbatim + authored fallbacks (package data);
│                                #   see contracts/prompts.md
├── components/                  # claim_extraction, triple_extraction, entity_matching, graph,
│                                #   root_selection, layerwise, compression, attribution
├── methods/                     # base (Method, registry, Toolkit), no_retrieval, flat_rag,
│                                #   claim_rag, claims (P0/P presets), example_top3_chunks
├── qa/                          # final prompt builder, answer extraction (lm-format-enforcer)
├── runner/                      # units, scheduler, two-phase execution, checkpoint, cache, manifest, budget
├── records/                     # record schemas, JSONL store, artifact store
└── eval/                        # scoring, report, trace, diff
requirements-kaggle.txt          # pinned extras not in the Kaggle image (vllm, lm-format-enforcer,
                                 #   FlagEmbedding, scispacy+model, llama-index-core, bm25s, faiss-cpu)
scripts/
└── pack_env.sh                  # tar the Python 3.11 env → offline `claimsqa-env` dataset
notebooks/
└── kaggle_run.ipynb             # copy code → install → env → main([...]) → status/report
tests/
├── unit/                        # matcher, upgma+numeric, triple parsing/fallbacks, layering,
│                                #   second-outermost start, once-per-root & per-root independence,
│                                #   pruning without refill, compression trigger, orderings,
│                                #   prompt rendering + paper-prompt hashes, answer parsing, scoring,
│                                #   config validation, gold import boundary, baseline context builders
├── integration/                 # smoke (fake models), arm equality, resume/no-duplicates, plugin
└── fixtures/                    # tiny corpus, 2 questions, scripted fake LLM outputs
```

**Structure Decision**: Single Python project with `src/` layout, installed editable on Kaggle.
Variant behavior lives in `components/` strategies and `methods/` plugins; the runner, scoring and
reporting never reference concrete methods, satisfying FR-015.

## Key Design Decisions (from research.md)

1. **Two-phase execution** (R9): context phase with the pipeline LLM, answer phase per QA model —
   Exp 2 loads one LLM at a time and reuses saved P contexts.
2. **Work unit = (question, ordering)** (R8): full pipeline per ordering per clarification Q4;
   content-addressed cache still dedups identical chunk extractions across orderings.
3. **GPU placement** (R2, R4): vLLM AWQ on cuda:0; embedder, reranker, SciSpaCy on cuda:1.
4. **PubMed** (R7): fetched once per query hash, stored, served offline; `probe-pubmed` verifies the
   GLKB route before runs (route unconfirmed from public docs).
5. **Session safety**: `--time-budget` stops between records; every record fsync'd; resume rebuilds
   completion index from JSONL; `--resume-from` imports prior outputs from read-only inputs.
6. **Prompts from the paper** (R17, [contracts/prompts.md](contracts/prompts.md)): Prompts 1–8
   verbatim; question rewriting, triple repair, entity and relation fallbacks are authored
   (recorded deviations); compression reuses Prompt 5; each model's chat template applied.
7. **Kaggle runtime** (R18): code/wheels/data/PubMed store as input datasets; weights in
   `/kaggle/tmp/hf`; GPU 0 = vLLM, GPU 1 = embedder/reranker/NER; 690-minute default time budget;
   internet needed only for preparation steps; `backend: hf` (bitsandbytes 4-bit) fallback if vLLM
   AWQ fails on T4.
8. **Baselines** (R16): B0 = Prompt 7 without `Contexts:`; B1 = reranked chunks, top
   `top_k_chunks` (default 5) concatenated into `Contexts:`; B2 = shared cached claims, reranked,
   top `top_n_claims` (default 30). All share relevance query, QA prompt, extraction, token budget;
   latency counts original (uncached) stage time.
9. **CLAIMS algorithm** (R19): P_0 roots = top `k` (default 10) by relevance → Prompt 4 test
   summaries → rerank → prune one-hop neighbors of higher-ranked roots, no refill; P roots = top `k`
   directly. For each root independently: layers over the entire reachable component (no cap);
   summarization starts at the second-outermost layer (outermost claims keep their text); each
   claim summarized once per root with Prompt 5 using its outer-adjacent summaries; compression via
   K-Means + Prompt 5 above 2,000 tokens; the concatenated root summaries are compressed the same
   way, recursively, if they exceed the 6,000-token QA budget (B1 drops lowest-relevance chunks,
   B2 lowest-relevance claims). Graph-size and call-count statistics logged per unit and projected
   in the smoke report.
11. **Backbone** (FR-019): only Exp 2 varies the QA model (`variants`); all other experiments use
    Mistral-7B-Instruct-v0.1 for every method, for both context building and answering.
12. **Hardware check** (FR-024c): every run/plan session verifies the accelerator (default 2× T4)
    before loading models and records hardware + backend in the manifest.

10. **Team execution** (R20, [contracts/work-plan.md](contracts/work-plan.md)): 4 members, one JSON
    work plan each (`plans/member{1..4}.json`, plan_id `team4-v1`); shards are question-ID ranges in
    file order or explicit ID lists (no shuffling); MMLU Exp 2–4 co-located with Exp 1; ordering rounds; `merge` validates and combines;
    `plan-split` rebalances from measured smoke weights.

## Team Split (plan_id `team4-v1`)

| Member | Plan items | Cost units (≈25% each) |
|---|---|---:|
| member1 | Exp 1 · MedQA [0, 842) | 5,894 |
| member2 | Exp 1 · MedQA [842, 1273) + Exp 1 · PubMedQA [0, 411) | 5,894 |
| member3 | Exp 1 · PubMedQA [411, 500) + Exp 1/2/3/4 · MMLU [0, 514) | 5,892 |
| member4 | Exp 1/2/3/4 · MMLU [514, 1089) | 5,894 |

member1 also prepares and shares `claimsqa-data` (corpora/indexes) once; every member prefetches
PubMed for their own plan, runs the smoke config, then runs their plan; one member runs `merge` and
the final reports.

## Kaggle Session Workflow

| Session | Internet | Inputs attached | Command(s) | Save as dataset |
|---|---|---|---|---|
| 1 | on | code | `prepare-data`, `build-corpus` (may need 2–3 sessions; resumable per source) | `claimsqa-data` |
| 2 | on + **GPU** | code, data | `probe-pubmed`; `prefetch-pubmed --plan plans/memberN.json` (runs rewrite + HyDE on the LLM; repeat until done) | `claimsqa-pubmed-memberN` |
| 3 | on | code, data, pubmed | `run --config smoke.yaml`, `report` — verifies vLLM/AWQ on T4, records the vLLM version that works on T4 | `claimsqa-wheels` (optional) |
| 4…N | off/on | code, wheels, data, pubmed, previous runs | `run --config expK.yaml --resume-from …` until `status` = complete | `claimsqa-runs-<n>` |
| final | off | code, runs | `report` per experiment | — |

## Risks

| Risk | Mitigation |
|---|---|
| Compute cost of full datasets × 5 orderings (hundreds–thousands of GPU-hours) | Cross-arm/experiment cache reuse; `--units-per-batch`; single-order mode and subsets available; progress/partial reports |
| Giant connected components (hub entities) make per-root summarization explode (roots × component size Prompt 5 calls) | Faithful by default; per-unit graph statistics + projected run time in smoke report; any cap only as a separate ablation applied equally to P_0 and P |
| Members' environments drift (different package/model versions, corpus version) | Shared code/wheels/data datasets pinned by version; environment fingerprint in `status`; `merge` rejects config/prompt/corpus mismatches and warns on model-revision differences |
| One member finishes much later than others | Ordering rounds give complete single-order results early; `plan-split` can re-split remaining work into new plans |
| GLKB API route/schema differs or service down | Configurable route; `probe-pubmed`; prefetch early; `offline_only` mode |
| AWQ kernels unsupported/slow on T4, or recent vLLM drops Turing support | Pin a T4-verified vLLM; else GPTQ; else `backend: hf` with bitsandbytes 4-bit for all models (recorded) |
| Authored prompts change results vs paper | Only 4 steps lack paper prompts; versioned, hashed, listed in `manifest.deviations` |
| Kaggle package installs break preinstalled torch/CUDA | Install only missing packages, pinned; offline wheels dataset |
| Output size limit (20 GB) | plain-JSON artifacts (no embeddings stored); `status` reports size; summaries not duplicated across arms (refs) |
| bge-reranker-v2-gemma memory on T4 | fp16, small batches; GPU 1 dedicated |

## Complexity Tracking

No constitution violations to justify.
