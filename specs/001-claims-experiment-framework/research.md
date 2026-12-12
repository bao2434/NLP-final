# Phase 0 Research: CLAIMS Experiment Framework

All Technical Context unknowns are resolved below. Each entry: **Decision / Rationale / Alternatives**.

## R1. Runtime environment (Kaggle)

- **Decision**: Target the Kaggle GPU notebook image (Python 3.11, CUDA, 2× Tesla T4 16 GB
  "GPU T4 x2" accelerator). Code is uploaded as a Kaggle dataset, copied to `/kaggle/working/src`,
  installed with `pip install -e`, and a notebook cell calls `claimsqa.cli.main([...])`.
  Inputs (`/kaggle/input/...`) are read-only; all writes go to a configurable `--output-dir`
  (default `/kaggle/working/runs`). Results persist across sessions by "Save Version" of the
  notebook output and re-attaching that output as an input dataset in the next session
  (`--resume-from` copies it back into the writable dir).
- **Rationale**: Matches clarification Q1; T4×2 gives one GPU for the generator and one for
  embedder/reranker/NER.
- **Alternatives**: P100 (single GPU, compute 6.0 — unsupported by vLLM AWQ kernels); TPU (no vLLM).

## R2. Generator backend and 4-bit quantization

- **Decision**: vLLM (offline `LLM` API) with AWQ 4-bit checkpoints, `dtype=half` (T4 lacks bf16),
  `max_model_len=8192`, `gpu_memory_utilization≈0.85` on GPU 0, greedy (`temperature=0`), fixed seed.
  Checkpoints (configs reference the repo's default branch; no pinning is required — these
  repos are long-established and version drift would not affect the within-account method
  comparison. The commit hash actually loaded is resolved and recorded in the manifest):
  - Mistral-7B-Instruct-v0.1 → `casperhansen/mistral-7b-instruct-v0.1-awq`
  - Qwen3-8B → `Qwen/Qwen3-8B-AWQ`
  - BioMistral-7B → `BioMistral/BioMistral-7B-AWQ-QGS128-W4-GEMM`
  A Hugging Face `transformers` backend and a deterministic `FakeGenerator` (scripted outputs)
  implement the same interface for CPU tests and smoke runs. Precision is a config field
  (`awq4` | `fp16`).
- **Rationale**: Clarification Q5 (4-bit); vLLM gives continuous batching (the paper reports ~2×
  speedup from it) and lm-format-enforcer integrates with vLLM logits processors. All three models
  have published AWQ builds.
- **Alternatives**: bitsandbytes NF4 via transformers (slower, no continuous batching); GPTQ
  (equally valid; kept as config option if an AWQ build misbehaves on T4).
- **Verification task**: first smoke run confirms AWQ kernels load on T4 (compute 7.5). If they do
  not, fall back to GPTQ builds — recorded as deviation.

## R3. Qwen3-8B "thinking" mode (Experiment 2)

- **Decision**: Disable thinking (`enable_thinking=False` in the chat template) for all calls.
- **Rationale**: Comparable output format and token budget with the other two models; greedy decoding
  of long reasoning traces is also discouraged by Qwen. Recorded in the manifest.
- **Alternatives**: Thinking on (much longer outputs, different protocol; could be an ablation later).

## R4. Embedding, reranker, NER placement

- **Decision**: `BAAI/bge-large-en-v1.5` (sentence-transformers, fp16) and
  `BAAI/bge-reranker-v2-gemma` (FlagEmbedding `FlagLLMReranker`, fp16, ~2.5B params) and SciSpaCy
  `en_core_sci_scibert` all on GPU 1. Reranker uses batch scoring of (question, passage) pairs.
- **Rationale**: Fits within 16 GB; keeps GPU 0 for vLLM KV cache.
- **Alternatives**: Quantizing the reranker (unnecessary, adds deviation).

## R5. Datasets and question IDs

- **Decision**: Load test questions from the **MIRAGE** benchmark file (`benchmark.json`, the MedRAG
  authors' release), which contains exactly MedQA-US 4-option (1,273), PubMedQA* (500, no gold
  context) and MMLU-Med (1,089 across the six topics). MMLU Validation (123) from `cais/mmlu`
  validation splits of the same six subjects (14+29+16+22+11+31). Question IDs are
  `{dataset}:{index:04d}` where index is the 0-based position in the pinned source file (file
  hash recorded); the dataset's own id is kept as `source_id`. No shuffling anywhere. Counts are asserted at load time (FR-001). PubMedQA options are
  `A. yes / B. no / C. maybe`.
- **Rationale**: Exact match to the paper's counts; one canonical file avoids split drift.
- **Alternatives**: Loading each dataset from its own HF repo (different splits/counts; PubMedQA
  labeled set includes contexts that would leak evidence).

## R6. Corpora and indexes

- **Decision**:
  - Simple Wikipedia: HF `wikimedia/wikipedia` config `20231101.simple`; BM25 only.
  - Medical textbooks: the raw MedQA textbooks (18 English `.txt` files from the MedQA release,
    one document per book), attached as a dataset. Not MedRAG's pre-chunked `textbooks` release,
    which would chunk twice.
  - StatPearls: NCBI Bookshelf StatPearls dump (`statpearls_NBK430685.tar.gz`, streamed) chunked
    with a line-for-line port of MedRAG's `statpearls.py` (hierarchical snippets, MedRAG
    `contents` = title + content). No re-splitting beyond the final ≤1,024 pass.
  - Chunking: LlamaIndex `SentenceSplitter(chunk_size=1000, chunk_overlap=200)` for Wikipedia and
    textbooks; PMC full text with LlamaIndex `SemanticSplitterNodeParser(buffer_size=1,
    breakpoint_percentile_threshold=95)` on bge-large; then special-character removal and a final
    `SentenceSplitter(1024)` pass for all inputs. Tokens are counted with LlamaIndex's default
    tokenizer (tiktoken). A dependency-free `builtin` splitter exists only for CPU tests.
  - BM25: `bm25s` with English stopwords and stemming (the backend of LlamaIndex `BM25Retriever`).
  - Dense: bge-large embeddings in a FAISS `IndexFlatIP` (normalized vectors) for textbooks and
    StatPearls; queries get bge's query instruction, as LlamaIndex `HuggingFaceEmbedding` adds it.
  - Fusion: reciprocal rank fusion as in LlamaIndex `QueryFusionRetriever(mode="reciprocal_rerank")`
    (k=60, 0-based ranks), each retriever returning its top 20, fused list trimmed to 3.
  - Each local source returns its top 3 chunks; PubMed its top 3 articles with all their chunks.
  - No chunk de-duplication across sources; entity de-duplication runs over every claim of every
    retrieved chunk from all sources at once.
  - PubMed: for each of GLKB's top 3 articles, the semantic chunks of its PMC full text if
    available (BioC full text includes title and abstract), else its abstract; all chunks kept.
  - Indexes are built once by `claimsqa build-corpus` (internet session), content-hashed, and
    uploaded as a Kaggle dataset. Corpus level is a filter over sources (`L1`…`L4`).
- **Rationale**: Mirrors the reference document §3; BM25 + flat FAISS is exact and deterministic.
- **Alternatives**: Approximate ANN (HNSW) — nondeterministic ordering; dense Wikipedia — not in paper.

## R7. PubMed / PMC retrieval (clarification Q2)

- **Decision**: `PubMedSource` wraps three HTTP calls, each with timeout, bounded retries with
  backoff, and polite rate limiting:
  1. GLKB semantic search (base URL `https://glkb.dcmb.med.umich.edu/api`; route and params held in
     config, e.g. `search/semantic_search`, scope `abstract`) → top 3 PMIDs + abstracts.
  2. NCBI PMC ID Converter (`https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/`) PMID → PMCID.
  3. BioC PMC API (`https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{PMCID}/unicode`)
     → full text, chunked with semantic sentence chunking (breakpoint 0.95, bge-large).
  The `PreparedQuery` and the PubMed results are stored in a persistent `pubmed_store` keyed by
  (qid, ordering index), with the query-text SHA-256 kept as a consistency check. `run` always
  loads the saved `PreparedQuery` instead of regenerating it (GPU greedy decoding is not
  bit-exact across batch compositions, so regenerated text could differ), and serves stored
  hits offline with no network. `claimsqa prefetch-pubmed` runs query
  preparation + PubMed fetch for a question list ahead of time.
- **Rationale**: Faithful to the paper, robust to Kaggle internet being disabled later.
- **Open verification**: GLKB's exact semantic-search route/params could not be confirmed from
  public docs (third-party IGVF docs reference `search/semantic_search`). Implementation includes a
  `probe-pubmed` command that issues one request and validates the response schema before any run.
- **Alternatives**: Local PubMed index (rejected in Q2).
- Sources: GLKB preprint (bioRxiv 10.1101/2024.09.22.614323), IGVF catalog docs, RRID SCR_026592.

## R8. Option orderings (clarification Q4)

- **Decision**: Ordering 0 = original; orderings 1–4 = permutations from
  `random.Random(hash(seed, question_id, i))`; guaranteed distinct from each other and from the
  original when the option count allows (PubMedQA has 3 options → 5 orderings out of 6
  permutations, still distinct). Each (question, ordering) is an independent **work unit**:
  query prep → retrieval → shared extraction → every arm's context → QA. Gold label is remapped
  per ordering only inside the scorer.
- **Rationale**: Clarification Q4; distinct permutations maximize positional-bias coverage.

## R9. Execution and checkpointing model

- **Decision**: Two-phase runner per work unit.
  - **Context phase**: query prep, retrieval, extraction (cached content-addressed), and each
    arm's `build_context` (pipeline LLM = Mistral).
  - **Answer phase**: final QA + answer extraction with the experiment's QA model(s).
  Experiment 2 runs the context phase once with Mistral, then loads each QA model in turn and runs
  only the answer phase over saved contexts (one LLM in GPU memory at a time).
  Checkpoint granularity: one `PredictionRecord` per (question, ordering, arm, qa_model) appended
  to JSONL and fsync'd; completion index rebuilt from JSONL on resume; duplicate keys rejected.
- **Cache**: plain JSONL files `cache/{stage}.jsonl`, one line `{key, stage, seconds, value}` per
  entry, key = SHA-256(stage, prompt_version, model_id+resolved commit hash+precision, stage config,
  input). Loaded into memory at start, appended on write. Shared by all arms and experiments.
  Embedding vectors are cached in memory only (on disk they would dominate the output size).
- **Rationale**: Satisfies FR-019, FR-023; every stored result can be read in a text editor
  (user decision: no database files). A killed process can only truncate the last line, which is
  removed on the next open.
- **Alternatives**: SQLite (originally chosen; rejected because the files cannot be read without a
  database tool); diskcache (extra dependency, many small files); pickle files (not inspectable).

## R10. Within-unit batching

- **Decision**: Within a work unit, LLM calls of the same stage are batched into one vLLM
  `generate` call (e.g., all chunks' claim extraction, all claims' triple extraction, all nodes of
  one summarization layer). Across units, processing is sequential to keep checkpoint semantics
  simple. A `--units-per-batch N` option allows batching the claim/triple stages across N units
  for throughput (checkpoint after the batch).
- **Rationale**: Major speedup on vLLM while keeping resume loss ≤ one batch.

## R11. Paper-unspecified parameters (FR-013) — documented defaults

| Setting | Default | Note |
|---|---|---|
| `compression.trigger_tokens` | 2000 | from paper |
| `compression.n_clusters` | `ceil(total_tokens / 1000)`, min 2 | paper unspecified |
| `compression.max_rounds` | 5 | then truncate in relevance order and flag |
| `kmeans.seed` | run seed | determinism |
| `qa.max_context_tokens` | 6000 | fits 8192 window with prompt and answer |
| `retrieval.per_source_k` | 3 | paper App. A.1 |
| `rrf.k` | 60 | standard RRF constant |
| `pubmed.retries` / timeout | 3 / 30 s | — |
| `claims.dedup` | exact match after whitespace/case normalization within document | paper says "deduplicate", method unspecified |
| `b1.top_k_chunks` | 5 | hyperparameter; chunks after reranking (see R16) |
| `b2.top_n_claims` | 30 | hyperparameter; paper unspecified for this baseline (see R16) |
| `generation.max_new_tokens` | per stage (claims 1024, triple 128, summary 512, QA 512) | — |

## R12. Answer extraction

- **Decision**: Second LLM call (same model as QA, per paper uses Mistral) with lm-format-enforcer
  `JsonSchemaParser({"answer": enum[option letters]})` through vLLM logits processor; on any failure
  the prediction is `null` and scored incorrect (spec edge case).

## R13. Method extensibility (US3)

- **Decision**: `Method` abstract base class with `name`, `Settings` (pydantic model), and
  `build_context(unit: WorkUnitView, tools: Toolkit, settings) -> MethodOutput`. Registration by
  `@register_method("name")`. Discovery: `claimsqa.methods` auto-imports every module in the package
  (`pkgutil.walk_packages`) plus any module listed in `--plugins` / config `plugins:`. A new method
  (e.g., RAPTOR) = one new file; zero edits elsewhere. `Toolkit` exposes shared, cached building
  blocks (generator, embedder, reranker, claim extractor, triple extractor, summarizer, compressor,
  tokenizer, artifact sink). Methods never receive gold answers (WorkUnitView has no label field).
- **Alternatives**: Python entry points (needs re-install on Kaggle); YAML-only pipelines (not
  expressive enough for RAPTOR-style trees).

## R14. Configuration

- **Decision**: YAML configs validated with pydantic v2. `configs/base.yaml` + `configs/experiments/
  exp{1..4}.yaml`; CLI `--set key.path=value` overrides. Resolved config is frozen and hashed into
  the manifest.

## R16. Baseline implementations (user decisions 2026-12-09)

Shared by all arms: one relevance query (original question + options for the ordering) for all
reranking; identical final QA template, greedy decoding, answer extraction, and
`qa.max_context_tokens`; reported latency uses each stage's original (uncached) compute time.

- **B0 `no_retrieval`**: no context. The QA prompt **omits the `Contexts:` line entirely**
  (prompt `qa_no_context.txt`), rather than leaving it empty. Used per QA model in Exp 2 as the
  parametric baseline.
- **B1 `flat_rag`**: all retrieved chunks for the unit are reranked with bge-reranker-v2-gemma
  against the relevance query; the **top `top_k_chunks` (hyperparameter, default 5)** are
  concatenated in rank order, formatted `[i] (source: title) text`, and placed in the `Contexts:`
  slot before the question and options. Whole chunks only; if the top-k exceed the token budget,
  lower-ranked chunks are dropped and `truncated` is flagged.
- **B2 `claim_rag`**: claims from the shared cached two-pass extractor (identical to P_0/P); no
  triples or graph; cross-document exact duplicates removed after lowercase/whitespace
  normalization; reranked against the relevance query (same cached scores as CLAIMS edges);
  **top `top_n_claims` (hyperparameter, default 30)** listed as bullets in relevance order,
  within the token budget.

## R17. Prompts (from the paper)

- **Decision**: Use the paper's Prompts 1–8 verbatim for every step they cover (HyDE, claim
  extraction ×2, triple extraction, claim-of-interest test summary, layerwise summary, final QA,
  answer extraction). Steps the paper describes but does not publish a prompt for (question
  rewriting, triple repair, entity-pair and relation fallbacks) use project-authored prompts,
  recorded as deviations. Compression reuses Prompt 5. Full catalogue, placeholders and parsing
  rules: [contracts/prompts.md](contracts/prompts.md).
- **Rationale**: Constitution I (faithful reproduction); paper App. E applies each model's own
  chat template, so prompts are single user turns rendered with `apply_chat_template`.
- **Kaggle**: prompts are package data inside the code dataset; the PDF is never read at runtime.

## R18. Kaggle runtime design

| Concern | Decision |
|---|---|
| Code | Uploaded as dataset `claimsqa-code` (repo snapshot); copied to `/kaggle/working/claimsqa`; `pip install -e . --no-deps` |
| Python deps | Kaggle's Python is 3.13 (late 2026), which has no packages for vLLM 0.6.3 / torch 2.4 (the last vLLM line supporting T4) or spaCy 3.7. `scripts/install_kaggle.sh` therefore builds a separate Python 3.11 environment in `/tmp/claimsqa-env` with `uv` from `requirements-kaggle.lock` (exact versions resolved for Linux; transformers capped <4.47 and pyarrow <21 for vLLM 0.6.3 / NumPy 1). Offline sessions restore it from the `claimsqa-env` dataset made by `scripts/pack_env.sh`. |
| vLLM on T4 | Pin a vLLM release verified on Turing (compute 7.5; no FlashAttention-2, uses xformers/triton attention, `dtype=half`). Pin chosen during the first GPU smoke run. If no pinned release loads AWQ on T4, the `hf` backend (transformers + bitsandbytes 4-bit NF4) is used for **all** models and arms — recorded deviation; the `Generator` interface makes this a config change (`backend: hf`). |
| Model weights | `HF_HOME=/kaggle/tmp/hf` (large scratch disk, not saved with outputs). Internet session: downloaded from the Hub (default branch; resolved commit hash recorded). Offline session: attached as Kaggle Models/datasets and referenced by local path in `model_registry`; manifest records the original repo + revision. Total ≈ 21 GB (3 AWQ LLMs, reranker, embedder). |
| GPU placement | `CUDA_VISIBLE_DEVICES` not changed; vLLM pinned to GPU 0 (`device` + `gpu_memory_utilization`), embedder/reranker/SciSpaCy `.to("cuda:1")`. Single-GPU fallback (P100 or 1×T4): all on cuda:0 with reduced `gpu_memory_utilization` (≈0.6). |
| Data | Datasets, corpora, BM25/FAISS indexes, PubMed store attached as input datasets (`claimsqa-data`, `claimsqa-pubmed`), read-only; opened in place (FAISS `read_index` with mmap, SQLite `mode=ro`). |
| Outputs | `/kaggle/working/runs/<run_id>/` (records JSONL, JSON artifacts, contexts JSONL, manifest, report) + `cache/*.jsonl`. Must stay < 20 GB; `status` prints output size and warns at 15 GB. |
| Session limit | `--time-budget` (minutes) defaults to 690 (11.5 h of the 12 h limit); runner stops between records and exits 3. Kaggle "Save Version" → output becomes a dataset → next session `--resume-from /kaggle/input/<that dataset>`. |
| Internet | Only `prepare-data`, `build-corpus`, `prefetch-pubmed`, `probe-pubmed`, and model download need it; `run` works with internet off when PubMed results are prefetched (`pubmed.offline_only: true`). |
| Notebook | `notebooks/kaggle_run.ipynb`: cells = (1) copy code + install, (2) set env vars, (3) `main([...])` for the chosen experiment, (4) `status`/`report`. No logic in the notebook. |
| Memory hygiene | Between answer-phase QA models (Exp 2): `del llm`, `gc.collect()`, `torch.cuda.empty_cache()`, and vLLM `destroy_model_parallel`; if memory is not released, the runner exits 3 and the next invocation continues with the next model (safe because of checkpoints). |

## R19. P_0 / P summarization details (user decisions 2026-12-09)

- **Layers**: per paper Definition 1, layer i = claims exactly i hops from the root claim, where two
  claims are adjacent when they share an entity node. Computed by BFS over entities from the root's
  endpoints: claim (u, v) is in layer `min(d(u), d(v)) + 1`; root = layer 0.
- **Start layer**: summarization starts at the **second-outermost layer**. Claims in the outermost
  layer are not sent to the LLM; their summary is their original claim text. Each claim in layer i
  (i < max) is summarized once per root with Prompt 5, using as `context_summaries` the summaries of
  its adjacent claims in layer i+1. Recorded as an interpretation of the paper.
- **Final-context compression (P_0 and P)**: after per-root summarization, the root summaries are
  concatenated in root order. If the result exceeds `qa.max_context_tokens` (6,000), the summaries
  are embedded, clustered with K-Means (`n_clusters = max(2, ceil(tokens / tokens_per_cluster))`,
  seeded), each cluster summarized with Prompt 5, and this repeats recursively until it fits;
  cluster summaries are ordered by the best root rank in each cluster. Only after
  `compression.max_rounds` is the context cut (lowest-ranked first) and flagged `truncated`.
  B1 drops whole lowest-relevance chunks and B2 drops lowest-relevance claims until the context
  fits; neither compresses.
- **No refill after pruning**: P_0 overlap pruning may leave fewer than 10 roots; the remaining
  roots are used as-is and the unit is flagged `fewer_than_k_roots`.
- **Root pipeline (P_0)**: take the top `k` claims by relevance (`k` = number of initial
  candidates, hyperparameter, default 10) → one-hop test summary per candidate (Prompt 4) → rerank
  candidates by test-summary score → remove candidates that are one-hop neighbors of a
  higher-ranked kept candidate, no refill → final roots. (P: top `k` by relevance, used directly.)
- **Per-root, independent summarization (paper-faithful)**: for each final root separately, the
  layers are computed from that root over everything reachable from it (its entire connected
  component, no depth/size cap). Summaries are not shared between roots: a claim reachable from
  several roots is summarized once per root. Within one root, each claim is summarized exactly once.
- **Shared multi-root summarization** (`layerwise_scope: shared`) is not used; it would deviate
  from the paper by splitting the component among roots. Not implemented in this feature.
- **Cost instrumentation**: every unit logs component size, layer count, Prompt 5 calls,
  compression events, and summarization time per root; the GPU smoke report includes these graph
  statistics and a projected full-run time, so infeasibility is detected before full runs. Any cap
  introduced later must be a separate ablation applied identically to P_0 and P.

## R20. Team execution with JSON work plans (4 Kaggle accounts)

- **Decision**: A JSON work plan per member ([contracts/work-plan.md](contracts/work-plan.md))
  lists (experiment, dataset, shard) items. Shards are question-ID ranges in file order or explicit
  ID lists (no shuffling); sharding is by question only (all arms and orderings stay together), and MMLU
  Experiments 2–4 are co-located with Experiment 1 for the same questions to reuse the cache.
  Plans run in ordering rounds (ordering 0 for all items first). A `merge` command validates
  disjoint, complete coverage and identical environments, then concatenates records into one run
  per experiment. `plan-split` balances plans with a cost model (defaults from paper Table 7, or
  measured smoke weights).
- **Rationale**: Splitting by arm or by experiment without co-location would break shared retrieval
  (constitution II) and multiply extraction cost; round scheduling gives usable single-order results
  early if quota runs out.
- **Alternatives**: One member per experiment (Exp 2–4 are ~10× cheaper than Exp 1 when cached, so
  load would be badly unbalanced and their caches would be rebuilt); shared live cache across
  accounts (not possible on Kaggle without external storage).
- **Committed split** `plans/member{1..4}.json` (plan_id `team4-v1`): member1 Exp 1 MedQA [0,842);
  member2 Exp 1 MedQA [842,1273) + PubMedQA [0,411); member3 Exp 1 PubMedQA [411,500) + Exp 1–4
  MMLU [0,514); member4 Exp 1–4 MMLU [514,1089). Each ≈ 25.0% of 23,573 cost units.

## R15. Testing

- **Decision**: pytest. Unit tests for all deterministic components (constitution VII); a smoke
  integration test that runs every registered method on 3 fixture questions with `FakeGenerator`,
  fake embedder/reranker and a tiny in-repo corpus, on CPU (SC-002). A GPU smoke config
  (`configs/smoke.yaml`, 15 questions = 5 per dataset, real models) for Kaggle. No test has a time
  limit.
