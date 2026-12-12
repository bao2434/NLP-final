---

description: "Task list for the CLAIMS Experiment Framework"
---

# Tasks: CLAIMS Experiment Framework

**Input**: Design documents from `specs/001-claims-experiment-framework/`

**Prerequisites**: plan.md, spec.md, research.md (R1–R20), data-model.md, contracts/ (cli.md,
method-plugin.md, experiment-config.md, prompts.md, work-plan.md), quickstart.md

**Tests**: Included — required by spec FR-029/FR-030 and constitution Principle VII. Within each
story, write tests first and confirm they fail before implementing.

**Organization**: Tasks are grouped by user story (US1 = Experiment 1 end-to-end, US2 = Experiments
2–4, US3 = method plugins/RAPTOR-readiness, US4 = trace/diff analysis, US5 = team work plans and merge).

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependency on incomplete tasks)
- **[Story]**: US1–US5 for user-story phases only
- Paths are relative to the repository root (`D:\project\NLP-final`)

## Path Conventions

Single Python project, `src/` layout: package `src/claimsqa/`, tests in `tests/`, configs in
`configs/`, Kaggle notebook in `notebooks/`.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization and basic structure

- [X] T001 Create the directory skeleton from plan.md "Source Code": `src/claimsqa/{config,data,corpora,retrieval,models,prompts/v1,components,methods,qa,runner,records,eval,cli_commands}/` each with `__init__.py`, plus `configs/experiments/`, `subsets/`, `scripts/`, `notebooks/`, `tests/{unit,integration,fixtures}/`
- [X] T002 Create `pyproject.toml` (setuptools, `src` layout, package name `claimsqa`, Python >=3.11, console script `claimsqa = claimsqa.cli:main`, package-data `claimsqa = ["prompts/v1/*.txt"]`, core deps: pydantic>=2, PyYAML, httpx, numpy, pandas, scipy, scikit-learn, networkx; optional extras `gpu` = vllm, transformers, lm-format-enforcer, sentence-transformers, FlagEmbedding, scispacy, llama-index-core, llama-index-retrievers-bm25, bm25s, faiss-cpu; `dev` = pytest, ruff)
- [X] T003 [P] Create `requirements-kaggle.txt` listing pinned versions of only the packages NOT preinstalled on the Kaggle image (vllm, lm-format-enforcer, FlagEmbedding, sentence-transformers, scispacy, the `en_core_sci_scibert` model tarball URL, llama-index-core, llama-index-retrievers-bm25, bm25s, faiss-cpu); add a header comment that torch/transformers come from the image and must not be reinstalled (research R18)
- [X] T004 [P] Configure pytest and ruff in `pyproject.toml` (`[tool.pytest.ini_options]` testpaths=tests, markers `gpu` and `network` skipped by default via `-m "not gpu and not network"`; `[tool.ruff]` line-length 100)
- [X] T005 [P] Create `.gitignore` excluding `runs/`, `data/`, `*.tmp`, `wheels/`, `__pycache__/`, `.venv/`, HF caches
- [X] T006 [P] Create `src/claimsqa/__init__.py` (exposes `__version__ = "0.1.0"`) and `src/claimsqa/__main__.py` calling `sys.exit(cli.main())`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core types, config, storage, models interface, prompts, method base — required by every story

**⚠️ CRITICAL**: No user-story work can begin until this phase is complete

### Tests for Foundational

- [X] T007 [P] Unit test config loading/merging/validation in `tests/unit/test_config.py`: base.yaml ← experiment yaml ← `--set a.b=c` overrides; `extra="forbid"` rejects unknown keys; `orderings ∈ {1, 5}`; `k ≥ 1`; `corpus_level ∈ {L1..L4}`; unique arm names; model names must exist in `model_registry`; `revision` optional (default branch), no pinning enforced; resolved config hash is stable across key order
- [X] T008 [P] Unit test the JSONL cache in `tests/unit/test_cache.py`: key = SHA-256(stage, prompt_version, prompt_hash, model id+resolved commit hash+precision, stage config, input); get/put round-trip of JSON; stores `compute_seconds` with value; survives reopen; WAL mode; concurrent read while writing
- [X] T009 [P] Unit test the JSONL record store in `tests/unit/test_record_store.py`: append + fsync; completion index rebuilt from file; duplicate key (`run_id`, `qid`, `ordering_index`, `arm`, `qa_model`) rejected; truncated last line (simulated crash) is ignored and logged
- [X] T010 [P] Unit test prompts in `tests/unit/test_prompts.py`: every file listed in contracts/prompts.md exists as package data; PAPER prompt files match SHA-256 hashes stored in `tests/fixtures/prompt_hashes.json`; each template renders with exactly its documented placeholders and raises on a missing key; `answer_extract.txt` renders literal `{"answer" : "a"}` braces
- [X] T011 [P] Unit test the gold-label import boundary in `tests/unit/test_gold_boundary.py`: `Question` has no answer field; static scan (ast) asserts no module under `src/claimsqa/` other than `claimsqa/eval/scoring.py` and `claimsqa/data/datasets.py` imports `GoldLabel`
- [X] T012 [P] Unit test the method registry in `tests/unit/test_method_registry.py`: `register_method` registers by name; duplicate name raises; `get_method("nope")` raises `KeyError` whose message lists all valid names; `Settings` with `extra="forbid"` rejects unknown keys

### Implementation for Foundational

- [X] T013 [P] Implement core data types in `src/claimsqa/data/types.py` per data-model.md: `Question` (`qid` "`{dataset}:{index:04d}`, index = 0-based position in the pinned source file (no shuffling); unique", `index` int, `source_id` str, `dataset` enum `pubmedqa|medqa|mmlu|mmlu_val`, `topic` str|null, `text` non-empty, `options` dict letter→str "3 (PubMedQA) or 4–5 options, letters contiguous from `A`" — NO answer field), `GoldLabel` (`qid`, `answer_text`), `OptionOrdering` (`qid`, `index` 0–4 "0 = original order", `permutation`, `seed`); all pydantic, frozen
- [X] T014 [P] Implement pipeline entity types in `src/claimsqa/records/schemas.py` per data-model.md: `PreparedQuery`, `Chunk`, `RetrievedChunk`, `RetrievalResult` (`pubmed_status` enum `ok|cached|failed|not_in_level`), `Triple` (`method` enum `direct|repair|entity_relation|scispacy`, fields non-empty), `Claim` (`claim_id` "`{chunk_id}#c{n}`", `extraction_pass` 1|2), `Entity` (`matcher` `upgma|exact_norm`, `is_numeric`), `RootSelection`, `RootSummary` (incl. `stats`), `MethodOutput` (`flags` list, `stage_timings`), `PredictionRecord` (key fields + `status` enum `done|failed_retrieval|error`), `RunManifest`
- [X] T015 Implement config schemas in `src/claimsqa/config/schema.py` (pydantic v2, `extra="forbid"`): `ModelSpec` (backend `vllm|hf|fake`, repo, revision, precision `awq4|gptq4|nf4|fp16`, max_model_len, device, gpu_memory_utilization, chat_template_kwargs), `GenerationConfig`, `RetrievalConfig` (per_source_k=3, rrf_k=60), `PubMedConfig` (base_url, search_route, params, retries=3, timeout_s=30, offline_only=false), `QAConfig` (max_context_tokens=6000), `CompressionConfig` (trigger_tokens=2000, tokens_per_cluster=1000, max_rounds=5), `ArmConfig` (name, method, settings dict), `ExperimentConfig` (experiment, datasets, question_list, corpus_level, orderings, seed, models, arms, varied_factor `arm|qa_model|corpus_level|k`, variants, prompts_version, deviations, plugins) with the validation rules in contracts/experiment-config.md
- [X] T016 Implement config loader in `src/claimsqa/config/loader.py`: deep-merge `configs/base.yaml` ← experiment file ← `--set` dotted overrides (YAML-parsed values); returns frozen `ExperimentConfig` and `config_hash` (SHA-256 of canonical JSON)
- [X] T017 [P] Create `configs/base.yaml` with the full defaults from contracts/experiment-config.md and research R11 (model_registry for mistral-7b-instruct-v0.1 → `casperhansen/mistral-7b-instruct-v0.1-awq`, qwen3-8b → `Qwen/Qwen3-8B-AWQ` with `enable_thinking: false`, biomistral-7b → `BioMistral/BioMistral-7B-AWQ-QGS128-W4-GEMM`, embedder, reranker, ner; no `revision` pins (default branch); `deviations` list: 4-bit AWQ, Qwen3 thinking disabled, MIRAGE dataset source, authored prompts rewrite/triple_repair/entity_pair/relation, outermost-layer claims not LLM-summarized)
- [X] T018 [P] Implement the content-addressed cache in `src/claimsqa/runner/cache.py`: plain JSONL files `cache/{stage}.jsonl` (lines `{key, stage, seconds, value}`; originally SQLite, changed so results are readable as text); `make_key(...)`, `get`, `put`, `get_or_compute(stage, key_parts, fn)` that records original compute time; read-only open mode for inputs
- [X] T019 [P] Implement the JSONL record store in `src/claimsqa/records/store.py`: `RecordStore(run_dir)` with `append(record)` (write line + flush + `os.fsync`), `completed_keys()`, tolerant reader skipping a corrupt trailing line, `iter_records(filter)`; and `ArtifactStore` writing gzip JSON to `artifacts/{arm}/{qid}__{ord}.json.gz` (qid sanitized for filenames)
- [X] T020 [P] Transcribe all prompt files from contracts/prompts.md into `src/claimsqa/prompts/v1/`: `rewrite_question.txt`, `hyde.txt`, `claim_extract.txt`, `claim_verify.txt`, `triple_extract.txt`, `triple_repair.txt`, `entity_pair.txt`, `relation.txt`, `claim_of_interest.txt`, `layerwise_summary.txt`, `qa.txt`, `qa_no_context.txt`, `answer_extract.txt` — PAPER prompts verbatim as given in the contract; then write their SHA-256 hashes to `tests/fixtures/prompt_hashes.json`
- [X] T021 Implement the prompt loader in `src/claimsqa/prompts/__init__.py`: `load(name, version="v1") -> Template` via `importlib.resources`; `render(name, **vars)` using `str.format_map` with a strict mapping that raises `KeyError` on missing placeholders; `prompt_hash(name)`; formatting helpers `format_options(options) -> "A. ...\nB. ..."`, `format_letter_choices(letters) -> "(A), (B), (C), or (D)"`, `format_claim_lines(claims) -> "CLAIM: ..."`, `format_bullets(texts)`
- [X] T022 Implement the generator interface in `src/claimsqa/models/generator.py`: `GenParams(max_new_tokens, temperature=0.0, seed)`; abstract `Generator.generate(prompts: list[str], params, json_schema=None) -> list[GenResult(text, n_in, n_out, seconds)]` where each prompt is a single user turn rendered through the model's chat template (`apply_chat_template`, no system role, passing `chat_template_kwargs`); a `CachedGenerator` wrapper that consults `runner/cache.py` per prompt and batches only misses
- [X] T023 [P] Implement `FakeGenerator` in `src/claimsqa/models/fake.py`: deterministic scripted responses keyed by prompt name + regex rules loaded from `tests/fixtures/fake_llm.yaml`, with a default fallback per prompt type (e.g., `CLAIM:` lines echoing sentences, `SUBJECT/PREDICATE/OBJECT` from first/last noun-ish words, `{"answer": "a"}`)
- [X] T024 [P] Implement `VLLMGenerator` in `src/claimsqa/models/vllm_backend.py`: loads `vllm.LLM(model=repo, revision, quantization="awq", dtype="half", max_model_len, gpu_memory_utilization, seed)` on GPU 0; greedy `SamplingParams(temperature=0, max_tokens)`; JSON-constrained decoding via lm-format-enforcer `JsonSchemaParser` + vLLM logits processor when `json_schema` given; `close()` releases GPU memory (`del`, `gc.collect()`, `torch.cuda.empty_cache()`, vLLM `destroy_model_parallel`)
- [X] T025 [P] Implement `HFGenerator` in `src/claimsqa/models/hf_backend.py` (fallback backend, research R18): transformers `AutoModelForCausalLM` with bitsandbytes 4-bit NF4 when `precision: nf4`, greedy batched generation with left padding, lm-format-enforcer `build_transformers_prefix_allowed_tokens_fn` for JSON, `close()`
- [X] T026 [P] Implement embedder/reranker/NER wrappers in `src/claimsqa/models/encoders.py`: `Embedder` (sentence-transformers bge-large-en-v1.5, fp16, device cuda:1 or cpu, normalized embeddings, batch size config), `Reranker` (FlagEmbedding `FlagLLMReranker` bge-reranker-v2-gemma, fp16, `score(query, passages) -> list[float]`, batched), `NER` (spaCy `en_core_sci_scibert`, `entities(text) -> list[str]`); plus `FakeEmbedder` (hashing bag-of-words vectors), `FakeReranker` (token-overlap score), `FakeNER` (capitalized/known-term spans) for CPU tests; all scoring/embedding calls go through the cache
- [X] T027 [P] Implement the tokenizer helper in `src/claimsqa/models/tokenizer.py`: `count(text)`, `truncate(text, n)` using the pipeline LLM's HF tokenizer (fake whitespace tokenizer in tests)
- [X] T028 Implement the model registry/factory in `src/claimsqa/models/registry.py`: builds `Generator`/`Embedder`/`Reranker`/`NER` from `ModelSpec`s, honouring `backend: fake` for tests; resolves and records the commit hash actually loaded (via `huggingface_hub` model info or the local snapshot directory name), plus id, repo, precision, quantization, for the manifest; device placement per research R18 (vLLM → GPU 0; encoders → cuda:1, or cuda:0 when only one GPU is visible); if a model cannot be loaded (e.g., no usable 4-bit build), stop before any unit uses it with exit 2 and a message naming the model
- [X] T029 Implement the method base in `src/claimsqa/methods/base.py` per contracts/method-plugin.md: `MethodSettings` (frozen, extra=forbid), abstract `Method` (`name`, `Settings`, `needs_retrieval`, `__init__(settings, tools)`, `build_context(unit) -> MethodOutput`), `register_method`, `get_method` (KeyError listing valid names), `list_methods`; `WorkUnitView` (read-only: qid, dataset, topic, question_text, options for this ordering, ordering_index, prepared_query, retrieval — no gold); `Toolkit` dataclass (generator, prompts, tokenizer, embedder, reranker, claims, triples, graph, summarizer, artifacts, timer, config) where component members are filled lazily in US1
- [X] T030 [P] Implement logging setup in `src/claimsqa/runner/logging_setup.py`: stderr + `{output_dir}/logs/{run_id}.log`, level from CLI
- [X] T127 Implement the hardware check in `src/claimsqa/runner/hardware.py` (ID appended after initial numbering): detect GPUs via `torch.cuda.device_count()` / `get_device_name()`; compare with `hardware.required_accelerator` from config or plan (`T4x2` default, `T4`, `P100`, `any`); on mismatch stop before loading any model with exit 2 and a message stating what was found; `allow_accelerator_mismatch: true` overrides and adds a manifest deviation; record GPU names, count, CUDA version and generator backend in the manifest; unit test with monkeypatched torch in `tests/unit/test_hardware.py`
- [X] T031 Create the CLI skeleton in `src/claimsqa/cli.py`: `main(argv: list[str] | None = None) -> int` with argparse global options (`--output-dir`, `--data-dir`, `--cache`, `--plugins`, `--log-level`) and subparsers registered by later tasks; never calls `sys.exit` when `argv` is given; maps exceptions to exit codes (`2` invalid config, `4` PubMed probe failed, `1` other) per contracts/cli.md
- [X] T032 [P] Create test fixtures in `tests/fixtures/`: `questions.json` (2 MMLU-style + 1 PubMedQA-style questions with gold in a separate `gold.json`), `corpus/` (≈10 short documents across sources wiki_simple/textbooks/statpearls), `pubmed_store.json` (canned PubMed hits for the fixture queries), `fake_llm.yaml` (scripted outputs), and `tests/conftest.py` fixtures building a fake Toolkit and a temp output dir

**Checkpoint**: Foundation ready — config, storage, prompts, model interfaces and method base exist and are unit-tested

---

## Phase 3: User Story 1 - Run Experiment 1: compare all methods on biomedical QA (Priority: P1) 🎯 MVP

**Goal**: Run B0, B1, B2, P_0, P on PubMedQA/MedQA/MMLU (full or subset, 1 or 5 orderings) with shared retrieval, resumable on Kaggle, producing accuracy/latency/win-loss/P_0-vs-P reports.

**Independent Test**: `pytest tests/integration/test_smoke_fake.py` (all arms, fixtures, CPU), then on Kaggle `main(["run","--config","configs/smoke.yaml"])` + `report` (quickstart §2–§4).

### Tests for User Story 1

- [X] T033 [P] [US1] Unit test option orderings in `tests/unit/test_orderings.py`: ordering 0 = original; orderings 1–4 seeded by (seed, qid, i), reproducible, pairwise distinct and distinct from original (PubMedQA 3 options: 5 distinct of 6 permutations); relabeled options keep text; `map_back(letter, ordering)` returns original letter
- [X] T034 [P] [US1] Unit test dataset loading in `tests/unit/test_datasets.py` using a small MIRAGE-format fixture: parsing to `Question` + `GoldLabel`; qid format `{dataset}:{index:04d}` from 0-based file order (no shuffling), `source_id` kept; PubMedQA options `A. yes / B. no / C. maybe`; count assertion function raises on mismatch with expected {pubmedqa: 500, medqa: 1273, mmlu: 1089, per-topic anatomy 135, college_biology 144, professional_medicine 272, clinical_knowledge 265, college_medicine 173, medical_genetics 100, mmlu_val 123}
- [X] T035 [P] [US1] Unit test chunking in `tests/unit/test_chunking.py`: SentenceSplitter 1000/200 settings applied for wiki/textbooks; final split ≤1,024 tokens; special-character removal; `chunk_id` = `{source}:{doc_id}:{n}`; char spans map back into the document
- [X] T036 [P] [US1] Unit test retrieval fusion and orchestration in `tests/unit/test_retrieval.py`: RRF with k=60 on known rank lists; per-source top-3 documents; corpus level L1..L4 source filtering; identical `RetrievalResult` returned for the same query hash (served from store)
- [X] T037 [P] [US1] Unit test the PubMed client/store in `tests/unit/test_pubmed.py` with mocked httpx (`respx` or a transport stub): GLKB search → 3 PMIDs; ID converter → PMCID; BioC JSON → passages chunked; store keyed by (qid, ordering) holds `PreparedQuery` + results and is served with network disabled; `run` reuses the saved `PreparedQuery` (no regeneration) and a query-hash mismatch is reported; `offline_only=true` + missing → `failed`; retries bounded to `pubmed.retries`; non-PMC article returns abstract only without failure
- [X] T038 [P] [US1] Unit test claim extraction parsing in `tests/unit/test_claim_extraction.py`: `CLAIM:` line regex (`^\s*CLAIM\s*:\s*(.+)`); pass-2 `NO_ADDITIONAL_CLAIMS` handling; pass-2 does not alter pass-1 claims; within-document dedup by lowercase/whitespace-normalized exact match; `claim_id` `{chunk_id}#c{n}`; `extraction_pass` set
- [X] T039 [P] [US1] Unit test triple extraction in `tests/unit/test_triple_extraction.py`: parsing `SUBJECT:/PREDICATE:/OBJECT:` lines; empty field → `repair` fallback with the right `problem` text; repair failure → `entity_relation` (first two distinct `ENTITY:` lines, then `RELATION:`); failure → `scispacy` with predicate `associated`; all fail → `triple=None` + flag; strict fallback order recorded in `Triple.method` and `raw_outputs`
- [X] T040 [P] [US1] Unit test entity matching in `tests/unit/test_entity_matching.py`: `exact_norm` key `" ".join(s.lower().split())` merges "Type 2 Diabetes" / " type 2  diabetes" but not "type 2 diabetes"/"type ii diabetes"; `upgma` with fake embeddings merges at cosine ≥ 0.8 via average linkage (distance cut 0.2) and not below; entities with >50% numeric characters (e.g., "120 mg", "1990") are never merged under `upgma`; representative = most frequent surface form (ties → shortest, then lexicographic); no edit-distance code path exists
- [X] T041 [P] [US1] Unit test the graph in `tests/unit/test_graph.py`: undirected multigraph, one edge per claim with `claim_id`, `relevance`, `doc_id`; parallel edges kept; claims without triples excluded; neighbor claims = claims sharing an endpoint entity
- [X] T042 [P] [US1] Unit test root selection in `tests/unit/test_root_selection.py`: `topk` returns top-k by relevance in order; `paper`: top-k candidates → test summaries via Prompt 4 (fake) → rerank by summary score → prune candidates that are one-hop neighbors of a higher-ranked kept root → NO refill (fewer than k roots + flag `fewer_than_k_roots`); fewer than k claims total handled
- [X] T043 [P] [US1] Unit test layerwise summarization in `tests/unit/test_layerwise.py` on hand-built graphs: layer i = claims exactly i hops from root (claim (u,v) layer = min(d(u),d(v))+1, root 0); whole reachable component included, other components excluded; outermost layer gets NO LLM call and keeps original text; summarization starts at second-outermost layer and proceeds inward; each claim summarized exactly once per root; each claim's `context_summaries` = summaries of adjacent claims in layer i+1 only; two roots in one component are summarized independently (a shared claim is summarized once per root); single-claim component returns the claim text; stats counted
- [X] T044 [P] [US1] Unit test compression in `tests/unit/test_compression.py`: works with any budget (2,000 layerwise; 6,000 final CLAIMS context, incl. ordering of cluster outputs by best root rank); no compression at ≤ budget; above it, K-Means with `n_clusters = max(2, ceil(tokens/1000))`, seeded, each cluster summarized with Prompt 5 (cluster members as `claims`, empty `context_summaries`); recursion until ≤ trigger or `max_rounds=5`, then truncation in relevance order with flag; events recorded
- [X] T045 [P] [US1] Unit test baseline context builders in `tests/unit/test_baselines.py`: B0 returns empty context and QA uses `qa_no_context.txt` (no `Contexts:` line); B1 reranks all retrieved chunks against "question + options" and keeps top `top_k_chunks` (default 5) formatted `[i] (source: title) text`, whole chunks only, drops overflow with `truncated` flag; B2 uses shared claims, removes cross-document normalized duplicates, keeps top `top_n_claims` (default 30) as `- claim` bullets in relevance order
- [X] T046 [P] [US1] Unit test QA and answer extraction in `tests/unit/test_qa.py`: Prompt 7 rendering with options for the ordering; Prompt 8 rendering with `(A), (B), ...`; JSON schema enum of lowercase valid letters; invalid/failed extraction → `parsed_option=None`; mapping to original letter
- [X] T047 [P] [US1] Unit test scoring and report math in `tests/unit/test_scoring_report.py`: accuracy per arm/dataset/topic/ordering and averaged over orderings; parse failures counted as incorrect and reported; mean/median latency; pairwise win/loss counts; P_0−P paired accuracy and latency differences; partial coverage label `partial n/N`; graph-statistics aggregation and projected GPU-hours = mean seconds per unit × remaining units / 3600
- [X] T048 [P] [US1] Integration test in `tests/integration/test_smoke_fake.py`: run `main(["--data-dir", fixtures, "--output-dir", tmp, "run", "--config", "configs/smoke_fake.yaml"])` (all five arms, 1 and 5 orderings, fake models) → exit 0, every unit has a `done` record per arm, `report` produces `summary.md`, `accuracy.csv`, `latency.csv`, `winloss_*.csv`, `p0_vs_p.csv`, `report.json`
- [X] T049 [P] [US1] Integration test in `tests/integration/test_arm_equality.py`: for every (qid, ordering) all arms share `retrieval_ref`; P0 and P artifacts have identical claims and triples (SC-004)
- [X] T050 [P] [US1] Integration test in `tests/integration/test_resume.py`: `--max-units 2` exits 3; rerun with same run id completes; simulated crash (truncate last JSONL line) resumes; no duplicate or missing keys; second run reports cache hits; `--resume-from` copies a read-only previous output dir

### Implementation for User Story 1

**Data**

- [X] T051 [P] [US1] Implement dataset loaders in `src/claimsqa/data/datasets.py`: load MIRAGE `benchmark.json` (medqa, pubmedqa, mmlu) and MMLU validation (cais/mmlu validation split for anatomy, clinical_knowledge, college_biology, college_medicine, medical_genetics, professional_medicine) from `{data_dir}/datasets/`; assign `qid = f"{dataset}:{index:04d}"` by 0-based position in file order and keep `source_id`; record the source file SHA-256; return `list[Question]` and a separate `dict[qid, GoldLabel]`; `assert_counts()` with the expected counts from T034; topic set for MMLU
- [X] T052 [P] [US1] Implement orderings in `src/claimsqa/data/orderings.py`: `make_orderings(question, n, seed) -> list[OptionOrdering]` (distinct permutations, seeded with `random.Random(f"{seed}:{qid}:{i}")`), `apply(question, ordering) -> relabeled options`, `map_back(letter, ordering)`
- [X] T053 [P] [US1] Implement subsets in `src/claimsqa/data/subsets.py`: read/write question-ID list files (one qid per line, `#` comments), `full` sentinel, deterministic order (dataset, then source order), hash of the list for the manifest; create `subsets/smoke.txt` (15 qids: 5 MMLU, 5 MedQA, 5 PubMedQA)
- [X] T054 [US1] Implement `prepare-data` subcommand in `src/claimsqa/cli_commands/prepare_data.py` (register in `cli.py`): download MIRAGE benchmark.json and MMLU validation into `{data_dir}/datasets/` (internet session), then run `assert_counts()`; marked `network` in tests

**Corpora and retrieval**

- [X] T055 [P] [US1] Implement chunking in `src/claimsqa/corpora/chunking.py`: LlamaIndex `SentenceSplitter(chunk_size=1000, chunk_overlap=200)` for wiki/textbooks; `semantic_chunk(text, embedder, breakpoint=0.95)` for PMC full text (sentence-by-sentence, split where cosine similarity between consecutive sentence embeddings falls below the 95th-percentile breakpoint); `final_split(text, max_tokens=1024)`; `clean(text)` special-character removal; produce `Chunk`s with spans
- [X] T056 [P] [US1] Implement corpus source readers in `src/claimsqa/corpora/sources.py`: Simple Wikipedia (HF `wikimedia/wikipedia` `20231101.simple`), MedQA textbooks (18 English textbooks, MedRAG release), StatPearls (NCBI Bookshelf dump, MedRAG hierarchical chunking reproduced) → iterables of (doc_id, title, text)
- [X] T057 [US1] Implement index building in `src/claimsqa/corpora/indexes.py`: BM25 (bm25s via LlamaIndex `BM25Retriever`, persisted) for all three local sources; dense FAISS `IndexFlatIP` over normalized bge-large embeddings for textbooks and StatPearls; chunk store (`chunks.jsonl` + `chunks.offsets.npy`: chunk_id → doc_id, source, title, text, span); `corpus_manifest.json` with content hashes; resumable per source; loaders open read-only (FAISS mmap)
- [X] T058 [US1] Implement `build-corpus` subcommand in `src/claimsqa/cli_commands/build_corpus.py` (register in `cli.py`): `--sources`, `--raw-dir`, writes to `{data_dir}/corpora/` (or `--output-dir` on Kaggle, to be saved as dataset)
- [X] T059 [P] [US1] Implement corpus levels in `src/claimsqa/corpora/levels.py`: `L1={wiki_simple}`, `L2=L1+{textbooks}`, `L3=L2+{statpearls}`, `L4=L3+{pubmed}`
- [X] T060 [US1] Implement query preparation in `src/claimsqa/retrieval/query_prep.py` (first load a saved `PreparedQuery` for (qid, ordering) from the PubMed store / context store and only generate when none exists): Prompt `rewrite_question.txt` → rewritten question; Prompt 3 `hyde.txt` → explanation + regex-parsed chosen letter (logged only); `query_text = rewritten + "\n" + formatted options + "\n" + explanation`; `query_hash`; uses cached generator; never touches gold
- [X] T061 [US1] Implement local retrievers in `src/claimsqa/retrieval/local.py`: `BM25Source` (wiki_simple) and `HybridSource` (textbooks, statpearls: BM25 + dense, fused with RRF k=60 in `src/claimsqa/retrieval/rrf.py`), each returning chunks of the top `per_source_k=3` documents with per-source ranks and scores
- [X] T062 [US1] Implement the PubMed client in `src/claimsqa/retrieval/pubmed_client.py`: httpx with timeout, bounded retries + backoff, rate limit; GLKB semantic search (`base_url` + `search_route` + `params` from config) → top-3 PMIDs + abstracts; NCBI ID converter `https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/` → PMCID; BioC `https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{PMCID}/unicode` → passages → `semantic_chunk` → `final_split`; response-schema validation
- [X] T063 [US1] Implement the PubMed store in `src/claimsqa/retrieval/pubmed_store.py`: `pubmed_store.jsonl` keyed by (qid, ordering index) storing the `PreparedQuery` (rewrite, HyDE explanation, query text, query SHA-256) and the PubMed results; `get`/`put`; read-only layering (input store from `/kaggle/input/...` checked first, writable store in output dir second); `offline_only` behaviour → `pubmed_status="failed"` when missing
- [X] T064 [US1] Implement retrieval orchestration in `src/claimsqa/retrieval/retrieve.py`: `retrieve(prepared_query, corpus_level) -> RetrievalResult` combining sources in the level, caching the full result by (query_hash, level, retrieval config); `pubmed_status` set; on PubMed failure the unit is marked `failed_retrieval` and no arm runs (spec edge case)
- [X] T065 [US1] Implement `prefetch-pubmed` and `probe-pubmed` subcommands in `src/claimsqa/cli_commands/pubmed.py` (register in `cli.py`): prefetch runs query prep (needs GPU: rewrite + HyDE on the LLM) + PubMed fetch for all units of a config/subset, resumable, with `--time-budget`, and saves the `PreparedQuery` for reuse by `run`; probe issues one request per service, validates schemas, exits 0 or 4

**CLAIMS components**

- [X] T066 [P] [US1] Implement claim extraction in `src/claimsqa/components/claim_extraction.py`: pass 1 Prompt 1 (`claim_extract.txt`, `text`=chunk) and pass 2 Prompt 2 (`claim_verify.txt`, `claims` = pass-1 lines, `text`) each batched over all chunks of the unit in one generator call; parse per T038; within-document dedup; cached per chunk text hash so arms/orderings reuse
- [X] T067 [P] [US1] Implement relevance scoring in `src/claimsqa/components/relevance.py`: `relevance_query(unit) = question_text + "\n" + formatted options`; `score_claims(claims, unit)` and `score_texts(texts, unit)` via cached reranker; shared by B1, B2, P_0, P
- [X] T068 [P] [US1] Implement triple extraction in `src/claimsqa/components/triple_extraction.py`: Prompt 6 batched for all claims; failing claims batched through `triple_repair.txt` (problem text per missing/malformed field), then `entity_pair.txt` + `relation.txt`, then SciSpaCy (first two distinct entities, predicate `associated`); records `Triple.method` and `raw_outputs`; cached per claim text
- [X] T069 [P] [US1] Implement entity matching in `src/claimsqa/components/entity_matching.py`: `ExactNormMatcher` (key `" ".join(s.lower().split())`) and `UPGMAMatcher(threshold=0.8)` (numeric isolation for strings with >50% numeric characters; others embedded with bge-large, `scipy.cluster.hierarchy.linkage(method="average", metric="cosine")` + `fcluster(t=1-threshold, criterion="distance")`; representative = most frequent surface form, ties → shortest, then lexicographic); both return `dict[surface_form, Entity]`; registry by name (`exact_norm`, `upgma`)
- [X] T070 [US1] Implement graph construction in `src/claimsqa/components/graph.py`: networkx `MultiGraph`; nodes = entities; one undirected edge per claim with a triple (key = claim_id; attrs claim text, relevance, doc_id, chunk_id); `neighbors(claim_id)`; `component_of(claim_id)`; `graph_hash`; serialization to node/edge lists for artifacts
- [X] T071 [US1] Implement root selection in `src/claimsqa/components/root_selection.py`: `TopKSelector(k)` and `PaperSelector(k, test_summary=True, prune_overlap=True)` — top-k candidates by relevance; Prompt 4 (`claim_of_interest.txt`: question, claim, `unique_contexts` = deduplicated one-hop neighbor claims as bullets) batched; rerank test summaries against the relevance query; reorder; prune one-hop neighbors of higher-ranked kept roots; no refill; produces `RootSelection`; flags per T042
- [X] T072 [US1] Implement compression in `src/claimsqa/components/compression.py`: `compress(texts, budget)` (budget 2000 inside layerwise, `qa.max_context_tokens` for the final CLAIMS context) — if total tokens ≤ budget return as is; else embed, `KMeans(n_clusters=max(2, ceil(tokens/1000)), random_state=seed, n_init=10)`, summarize each cluster with Prompt 5 (members as `claims`, empty `context_summaries`), repeat up to `max_rounds=5`, then truncate in relevance order with flag; returns texts + events
- [X] T073 [US1] Implement layerwise summarization in `src/claimsqa/components/layerwise.py`: for each root independently: BFS over entities from the root's endpoints to compute claim layers over the whole reachable component; outermost layer summaries = original claim text (no LLM call); from second-outermost layer inward, for each claim gather summaries of adjacent claims in layer i+1, `compress` if >2,000 tokens, call Prompt 5 (`context_summaries` bullets, `claims` = the claim) — batched per layer; each claim once per root; output `RootSummary` with `stats` (component_claims, n_layers, prompt5_calls, compression_calls, seconds); cached by (graph hash, root claim id, settings, prompt hashes)
- [X] T074 [P] [US1] Implement source attribution in `src/claimsqa/components/attribution.py`: collect doc_ids of claims processed under the kept roots, rerank those documents (their chunk text) against the final context, return ordered list
- [X] T075 [US1] Wire component members into `Toolkit` in `src/claimsqa/methods/toolkit.py`: `build_toolkit(config, models, cache, unit_artifact_sink)` exposing `claims`, `triples`, `graph` (with matchers), `summarizer` (layerwise + compress), `relevance`, `timer` (context manager recording stage seconds incl. original compute time for cache hits)

**Methods**

- [X] T076 [P] [US1] Implement B0 in `src/claimsqa/methods/no_retrieval.py`: `@register_method("no_retrieval")`, `needs_retrieval=False`, empty context, sets `qa_prompt="qa_no_context"` in output metadata
- [X] T077 [P] [US1] Implement B1 in `src/claimsqa/methods/flat_rag.py`: `@register_method("flat_rag")`, `Settings(top_k_chunks: int = 5)`; rerank all retrieved chunks with the relevance query, take top `top_k_chunks`, format `[i] ({source}: {title}) {text}`, whole chunks within `qa.max_context_tokens` (drop the lowest-relevance whole chunks until it fits, flag `truncated`); artifacts: chunk ids, scores, included ids, context tokens
- [X] T078 [P] [US1] Implement B2 in `src/claimsqa/methods/claim_rag.py`: `@register_method("claim_rag")`, `Settings(top_n_claims: int = 30)`; shared cached claim extraction; cross-document normalized-duplicate removal; relevance ranking; top `top_n_claims` as `- claim` bullets within budget (drop the lowest-relevance claims until it fits, flag `truncated`); artifacts: claims with source doc/chunk, scores, selected ids
- [X] T079 [US1] Implement CLAIMS in `src/claimsqa/methods/claims.py`: `@register_method("claims")`, `Settings(preset: Literal["P0","P"] | None, entity_matcher: Literal["upgma","exact_norm"], upgma_threshold=0.8, root_selector: Literal["paper","topk"], k: int = 10, test_summary: bool, prune_overlap: bool, compression_trigger: int = 2000)` with presets `P0 = {upgma, paper, test_summary=True, prune_overlap=True}` and `P = {exact_norm, topk, test_summary=False, prune_overlap=False}`; pipeline claims → triples → relevance → matcher → graph → root selection → per-root layerwise → concatenate root summaries in final root order separated by blank lines; if over `qa.max_context_tokens`, call `compress(summaries, budget=qa.max_context_tokens)` recursively (K-Means in embedding space + Prompt 5; cluster outputs ordered by best root rank) and only after `max_rounds` cut lowest-ranked content with flag `truncated` → attribution (P0); artifacts: claims, triples, entities, graph, root selection, root summaries, attribution, graph stats

**QA, runner, records, reports**

- [X] T080 [P] [US1] Implement final QA in `src/claimsqa/qa/answer.py`: build Prompt 7 (`qa.txt`: `context_claims`, `question`, `answer_choices` = formatted options for the ordering) or `qa_no_context.txt`; generate with QA model (`max_new_tokens.qa`); Prompt 8 (`answer_extract.txt`, `answer_choices` = `(A), (B), ...`) with JSON schema `{"answer": enum[lowercase letters]}`; parse → uppercase letter or None; map back to original letter
- [X] T081 [US1] Implement work units and scheduling in `src/claimsqa/runner/units.py`: expand questions (subset/full, deterministic order) × orderings into `WorkUnit`s; skip completed keys; `--datasets`, `--arms`, `--max-units` filters
- [X] T082 [US1] Implement the two-phase executor in `src/claimsqa/runner/executor.py`: context phase per unit (query prep → retrieval → for each arm `build_context`, artifacts saved, `MethodOutput` persisted to a context store keyed by (run, qid, ordering, arm)); answer phase per QA model (load model, answer each pending context, write `PredictionRecord` with prompt, tokens, raw output, extraction, latency per stage incl. original compute seconds, cache_hits, status); `failed_retrieval` units recorded and skipped; exceptions per unit recorded as `status=error` without aborting the run; `--phase context|answer|all`; `--units-per-batch` batching of extraction stages
- [X] T083 [US1] Implement time budget and stop handling in `src/claimsqa/runner/budget.py`: `--time-budget` minutes (default 690 when `KAGGLE_KERNEL_RUN_TYPE` env var present) checked between records; SIGINT/KeyboardInterrupt finishes the current record write then exits with code 3
- [X] T084 [US1] Implement the run manifest in `src/claimsqa/runner/manifest.py`: create/update `RunManifest` (resolved config, config hash, models with revisions/precision/quantization, corpus manifest hashes, question list hash and count, orderings + seed, code version, deviations, sessions list with start/end/units completed); refuse to resume if config hash differs
- [X] T085 [US1] Implement `--resume-from` import in `src/claimsqa/runner/resume.py`: copy a previous run directory and cache from a read-only input path into `--output-dir` if not already present (no overwrite of newer files)
- [X] T086 [US1] Implement scoring in `src/claimsqa/eval/scoring.py`: join records with `GoldLabel` (only module allowed to load gold besides the loader), compute `correct` per record (gold option text vs parsed original-letter text), write `scored.jsonl`
- [X] T087 [US1] Implement reports in `src/claimsqa/eval/report.py`: from records only — accuracy by arm/variant × dataset × topic × ordering and averaged; parse-failure and retrieval-failure counts; latency mean/median end-to-end and per stage; pairwise win/loss matrices; P_0 vs P paired accuracy and latency differences; accuracy-vs-latency table; graph statistics (component size mean/max, layers, Prompt 5 calls per unit) and projected full-run GPU-hours; coverage label `complete` or `partial n/N`; data source label (full or subset name) and orderings averaged; provenance block in `report.json` and the `summary.md` header (config hash, model ids and loaded revisions, corpus/index versions, seeds, orderings, question-ID list path and hash); shared-retrieval check (all arms of each unit share `retrieval_ref`) that stops the report on failure (constitution Gate 2); outputs per contracts/cli.md
- [X] T088 [US1] Implement `run`, `status`, `report` subcommands in `src/claimsqa/cli_commands/run.py` (register in `cli.py`): all options from contracts/cli.md (`--config`, `--set`, `--run-id`, `--datasets`, `--subset`, `--arms`, `--resume-from`, `--max-units`, `--time-budget`, `--units-per-batch`, `--phase`, `--retry-failed`, `--dry-run`); config validation before any model load (exit 2); `--dry-run` prints unit counts; `status` prints done/failed/remaining per arm/variant/dataset and output-dir size (warn ≥15 GB) without loading models; `report [--partial]`
- [X] T089 [P] [US1] Create experiment configs: `configs/experiments/exp1.yaml` (arms B0 `no_retrieval`, B1 `flat_rag {top_k_chunks: 5}`, B2 `claim_rag {top_n_claims: 30}`, P0 `claims {preset: P0, k: 10}`, P `claims {preset: P, k: 10}`; datasets pubmedqa, medqa, mmlu; corpus L4; orderings 5), `configs/smoke.yaml` (same arms plus `X3 example_top3_chunks`, `question_list: subsets/smoke.txt` = 15 questions (5 per dataset), orderings 1, real models), `configs/smoke_fake.yaml` (fake backends, fixtures)
- [X] T090 [US1] Create the Kaggle notebook `notebooks/kaggle_run.ipynb`: cell 1 copy `/kaggle/input/claimsqa-code` → `/kaggle/working/claimsqa`, install (`pip install -r requirements-kaggle.txt` or `--no-index --find-links /kaggle/input/claimsqa-wheels`), `pip install -e . --no-deps`; cell 2 env (`HF_HOME=/kaggle/tmp/hf`, `TOKENIZERS_PARALLELISM=false`); cell 3 variables (EXPERIMENT, RUN_ID, RESUME_FROM) + `main([...run...])`; cell 4 `status` and `report --partial`; no logic beyond argument lists

**Checkpoint**: Experiment 1 runs end-to-end on fixtures (CPU) and on Kaggle smoke config; resumable; reports generated

---

## Phase 4: User Story 2 - Run Experiments 2, 3, and 4 as configured variations (Priority: P2)

**Goal**: Exp 2 (QA model: Mistral/Qwen3/BioMistral × {B0, P}), Exp 3 (corpus L1–L4 for P), Exp 4 (k ∈ {5,10,15} for P), each varying exactly one factor and reusing cached work.

**Independent Test**: `pytest tests/integration/test_variants_fake.py`; on Kaggle each of exp2/3/4 on the 5 MMLU questions of `subsets/smoke.txt` produces one report row per variant with identical manifests otherwise (quickstart §7).

### Tests for User Story 2

- [X] T091 [P] [US2] Unit test variant expansion in `tests/unit/test_variants.py`: `varied_factor` ∈ {arm, qa_model, corpus_level, k}; expansion yields one variant per value; all other resolved fields identical across variants (constitution II); a config that changes a second field across variants is rejected; `mmlu_val` rejected in report configs
- [X] T092 [P] [US2] Integration test in `tests/integration/test_variants_fake.py`: exp2 with three fake QA models — P context built once (single context-phase record set) and reused for all three models, B0 answered per model, report shows parametric vs augmented accuracy and gain per model; exp3 — each level retrieves only its sources; exp4 — k=5/10/15 reuse cached per-root summaries (cache hits recorded) and report accuracy + per-stage latency per k

### Implementation for User Story 2

- [X] T093 [US2] Implement variant expansion in `src/claimsqa/config/variants.py`: expand `variants` of `varied_factor` into per-variant resolved configs with variant ids (`qa=qwen3-8b`, `L2`, `k=15`); for `qa_model` a variant sets `models.qa_models=[v]` while `pipeline_llm` stays the default; validate single-factor difference and that every non-Exp-2 config uses the default backbone (mistral-7b-instruct-v0.1) for pipeline and QA; feed into units/executor so records carry `variant`
- [X] T094 [US2] Extend the executor answer phase for multiple QA models in `src/claimsqa/runner/executor.py`: iterate `models.qa_models` sequentially, load → answer all pending contexts → `close()`; if GPU memory is not released, persist progress and exit 3 so the next invocation continues with the next model
- [X] T095 [US2] Apply corpus-level variants in `src/claimsqa/retrieval/retrieve.py` and `src/claimsqa/runner/units.py`: corpus level per variant; retrieval cache keyed by level; PubMed only queried at L4
- [X] T096 [US2] Apply k variants in `src/claimsqa/methods/claims.py` and `src/claimsqa/components/layerwise.py`: `k` from the variant overrides arm settings; per-root summary cache key excludes k so roots shared across k values reuse summaries
- [X] T097 [US2] Extend reports for variants in `src/claimsqa/eval/report.py`: one row per variant; Exp 2 table (model × {B0, P} accuracy and gain); Exp 3 accuracy per level; Exp 4 accuracy, mean/median end-to-end and per-stage latency per k
- [X] T098 [P] [US2] Create `configs/experiments/exp2.yaml`, `exp3.yaml`, `exp4.yaml` exactly as in contracts/experiment-config.md (MMLU only; exp2 `varied_factor: qa_model`, `variants: [mistral-7b-instruct-v0.1, qwen3-8b, biomistral-7b]`, pipeline LLM stays Mistral, arms B0 + P; exp3 variants L1–L4 with arm P k=10; exp4 variants 5, 10, 15 with arm P), and fake counterparts in `configs/fake/exp{2,3,4}.yaml` for tests

**Checkpoint**: Experiments 2–4 run and report with one varied factor each

---

## Phase 4b: User Story 5 - Split the experiments across four team members' Kaggle accounts (Priority: P2)

(Task IDs T115–T126 were appended after the initial list; execute this phase after Phase 4 and
before launching full runs.)

**Goal**: Each member runs a JSON work plan (experiments × dataset shards); outputs merge into one
run per experiment. Committed plans: `plans/member{1..4}.json` (plan_id `team4-v1`).

**Independent Test**: `pytest tests/integration/test_team_plans.py` — 4 generated plans over the
fixtures, each run into its own output dir with fake models, merged; merged report equals a single
full run (SC-010); quickstart §8.

### Tests for User Story 5

- [X] T115 [P] [US5] Unit test work-plan parsing and resolution in `tests/unit/test_workplan.py`: schema per contracts/work-plan.md (`plan_version` 1, `schedule` `ordering_rounds|item_order`, `orderings` 1|5, `range` "half-open `[start, end)` of question indices in file order; `0 ≤ start < end ≤ N`", exactly one of `range`/`ids`/`subset`, every id in `ids` exists, dataset must belong to the experiment); range resolution uses file order with no shuffling; overlapping items in one plan rejected; resolved qid list hash stable
- [X] T116 [P] [US5] Unit test plan splitting in `tests/unit/test_plan_split.py`: with default weights (Exp1 1.40, Exp2 0.04, Exp3 0.52, Exp4 0.09 per unit; MMLU co-located; 5 orderings) and real dataset sizes, `plan-split --members 4` reproduces exactly the committed `plans/member{1..4}.json` items; each member within 25% ± 5% (SC-009); all arms/orderings of a question on one member; MMLU Exp 2–4 ranges equal that member's Exp 1 MMLU range; full coverage, no overlap
- [X] T117 [P] [US5] Unit test round scheduling in `tests/unit/test_rounds.py`: with `ordering_rounds`, unit order is all items at ordering 0 (in item order), then ordering 1, …; resume continues in the same order; `item_order` runs each item fully
- [X] T118 [P] [US5] Unit test merge validation in `tests/unit/test_merge.py`: rejects different `plan_id`, overlapping shards, missing shards (unless `--partial`), config-hash mismatch after removing shard fields, different prompt hashes/corpus hashes, duplicate record keys; different recorded model revisions produce a warning (in merge output and report) but do not fail; accepts valid inputs and preserves `member` per record
- [X] T119 [P] [US5] Integration test in `tests/integration/test_team_plans.py`: generate 4 plans for the fixture datasets, run each with `run --plan` and fake models into separate dirs, `merge`, `report`; merged accuracy/latency/win-loss tables equal those of one `run --config` over all fixture questions (SC-010)

### Implementation for User Story 5

- [X] T120 [US5] Implement work plans in `src/claimsqa/runner/workplan.py`: pydantic `WorkPlan`/`PlanItem` per data-model.md; `load_plan(path)`; `ordered_qids(dataset)` (file order, no shuffling); item selection by `range`, `ids` or `subset`; `required_accelerator` (default `T4x2`); `resolve(plan) -> list[ResolvedItem(run_config, qids, shard_meta)]` applying `base_config` + `config_overrides` + experiment file, restricting datasets to the item's dataset, and setting `orderings`
- [X] T121 [US5] Implement round scheduling across plan items in `src/claimsqa/runner/units.py` and `src/claimsqa/runner/executor.py`: `ordering_rounds` iterates ordering index outermost, then items in plan order, then qids; each item writes into its experiment's run dir (run id = experiment + config hash without shard fields) with `member` on every record and `plan_id`/`member`/`shard` in the manifest; time budget/resume work across items
- [X] T122 [US5] Implement `plan-split` in `src/claimsqa/runner/plan_split.py`: cost model from contracts/work-plan.md (defaults or `--weights-from` smoke `report.json` stage timings), per-question costs by dataset (MMLU includes co-located Exp 2–4), contiguous partition over the dataset sequence MedQA → PubMedQA → MMLU (question indices in file order) into N members, placing member i's end at the question boundary whose cumulative cost is nearest to i × total/N; writes `member{i}.json` with `estimate`; prints the cost table
- [X] T123 [US5] Implement `merge` in `src/claimsqa/eval/merge.py`: load plans and member output dirs; validations from T118; write merged run dir per experiment (concatenated records, artifacts copied or referenced, combined manifest listing members and their full shard ID lists, coverage); `--partial` writes `covered_qids.txt` next to the report and the report cites it
- [X] T124 [US5] Register `run --plan`, `plan-split`, `merge`, `status --plan` in `src/claimsqa/cli_commands/team.py` and `src/claimsqa/cli_commands/run.py` (mutually exclusive `--config`/`--plan`); `status --plan` shows progress per item and round plus the environment fingerprint (package versions, model revisions, prompt hashes, corpus hashes)
- [X] T125 [US5] Extend `prefetch-pubmed` in `src/claimsqa/cli_commands/pubmed.py` to accept `--plan` (prefetch only the member's shards)
- [X] T126 [P] [US5] Validate the committed plans `plans/member1.json` … `plans/member4.json` against the schema (keep them in sync with `plan-split` output, T116) and update `notebooks/kaggle_run.ipynb` with a `MEMBER` variable that selects `plans/{MEMBER}.json` for `run --plan`, `status --plan` and `prefetch-pubmed --plan`

**Checkpoint**: Each member can run their own plan; merged results report as one run

---

## Phase 5: User Story 3 - Add a new method such as RAPTOR without changing existing code (Priority: P3)

**Goal**: New methods are single files discovered automatically (or via `--plugins`), selectable in any experiment, reusing the shared Toolkit.

**Independent Test**: `pytest tests/integration/test_plugin.py` — a temp plugin module adds a method, runs as an extra arm in the fake smoke run, appears in the report; no existing file modified (quickstart §6).

### Tests for User Story 3

- [X] T099 [P] [US3] Integration test in `tests/integration/test_plugin.py`: write a temp module registering `my_method` (top-2 chunks), pass via `--plugins`, add arm via `--set`, run fake smoke → arm in report with complete records and artifacts; misspelled method → exit 2 before model load with message listing valid names; `list-methods` shows the plugin with its JSON settings schema
- [X] T100 [P] [US3] Unit test auto-discovery in `tests/unit/test_discovery.py`: every module in `claimsqa.methods` is imported automatically; `example_top3_chunks` is registered without being referenced anywhere else

### Implementation for User Story 3

- [X] T101 [US3] Implement method discovery in `src/claimsqa/methods/__init__.py`: import every submodule via `pkgutil.walk_packages` at package import; `load_plugins(modules: list[str])` importing extra modules from `--plugins` and config `plugins:` (module path or `.py` file path), errors reported clearly
- [X] T102 [P] [US3] Implement the demo method in `src/claimsqa/methods/example_top3_chunks.py`: `@register_method("example_top3_chunks")`, `Settings(n: int = 3)`, concatenates the first `n` retrieved chunks in retrieval order; documented as the copy template for new methods
- [X] T103 [US3] Implement `list-methods` subcommand in `src/claimsqa/cli_commands/methods.py` (register in `cli.py`): prints name, `needs_retrieval`, and `Settings.model_json_schema()` for each registered method including plugins
- [X] T104 [P] [US3] Write `docs/adding-a-method.md`: steps to add a method (copy example, `register_method`, `Settings`, use `Toolkit` members, store artifacts, add arm to a config), the rules from contracts/method-plugin.md, and the RAPTOR skeleton (tree_depth, cluster_threshold, top_k_nodes; embed → cluster → per-level Prompt summaries via `tools.generator` → collapsed-tree retrieval)

**Checkpoint**: A new method can be added with zero edits to existing files

---

## Phase 6: User Story 4 - Inspect evidence and failures for qualitative analysis (Priority: P4)

**Goal**: Per-question traces and arm disagreement lists from saved records, no models loaded.

**Independent Test**: `pytest tests/integration/test_trace_diff.py` after the fake smoke run (quickstart §5).

### Tests for User Story 4

- [X] T105 [P] [US4] Integration test in `tests/integration/test_trace_diff.py`: `trace` for a (qid, ordering, arm) contains retrieval hits with ranks, claims with source doc/chunk, triples with fallback method, entities, graph summary, roots and scores, root summaries, final prompt, raw output, parsed option, correctness, latencies; `diff --arm-a P0 --arm-b P` lists exactly the qids where one arm is correct; both run with no model loaded

### Implementation for User Story 4

- [X] T106 [US4] Implement traces in `src/claimsqa/eval/trace.py`: assemble a Markdown trace from the PredictionRecord, retrieval cache entry and JSON artifact; claim IDs linked to document IDs/titles; sections per stage
- [X] T107 [P] [US4] Implement disagreements in `src/claimsqa/eval/diff.py`: from scored records, per (qid, ordering) where exactly one of two arms is correct; optional `--dataset`; CSV + stdout
- [X] T108 [US4] Implement `trace` and `diff` subcommands in `src/claimsqa/cli_commands/analysis.py` (register in `cli.py`) with options from contracts/cli.md

**Checkpoint**: All user stories independently functional

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Kaggle packaging, reproducibility tooling, documentation, validation

- [X] T109 [P] Write `scripts/build_wheels.sh`: `pip download -r requirements-kaggle.txt -d wheels/` for the offline `claimsqa-wheels` dataset, plus the scispacy model tarball
- [X] T111 [P] Write `README.md`: purpose, install (local CPU, Kaggle), the Kaggle session workflow table from plan.md, commands, outputs layout, deviations list, link to docs/adding-a-method.md
- [ ] T112 Add a GPU smoke test marked `gpu` in `tests/integration/test_smoke_gpu.py` running `configs/smoke.yaml` on Kaggle and asserting complete records for every arm (no time limit); record the vLLM version found to work on T4 into `requirements-kaggle.txt`
- [X] T113 Run `ruff check src tests` and `pytest` (CPU) and fix issues across `src/claimsqa/`
- [ ] T114 Run the quickstart.md validation scenarios §0–§6 and record results (pass/fail, timings, graph statistics, projected GPU-hours) in `specs/001-claims-experiment-framework/validation.md`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: none
- **Foundational (Phase 2)**: after Setup — blocks all stories
- **US1 (Phase 3)**: after Foundational
- **US2 (Phase 4)**: after US1 (reuses the pipeline, executor, reports; spec: "depend on the pipeline built for Story 1")
- **US5 (Phase 4b)**: after US1 (and US2 for the MMLU co-located items); required before the team launches full runs
- **US3 (Phase 5)**: after Foundational; its integration test uses the US1 fake smoke run, so practically after T048–T089
- **US4 (Phase 6)**: after US1 (needs records/artifacts)
- **Polish (Phase 7)**: after desired stories (T110 removed with the dropped determinism criterion)

### Within US1 (key chains)

- T051–T053 → T081
- T055–T057 → T058; T057, T059 → T061; T062 → T063 → T064 → T065; T060, T061, T064 → T082
- T066, T068, T067 → T069 → T070 → T071 → T072 → T073 → T074 → T075 → T079
- T075 → T076–T079 → T082; T080 → T082; T082 → T083 → T088; T084, T085 → T088; T086 → T087 → T088
- Tests T033–T050 are written before their implementation tasks and must fail first

### Parallel Opportunities

- Setup: T003–T006
- Foundational tests T007–T012 together; implementations T013, T014, T017, T018, T019, T020, T023–T027, T030, T032 together
- US1 tests T033–T050 together; data T051–T053; corpora T055, T056, T059; components T066–T069 and T074; methods T076–T078; T080, T089
- US3 and US4 can proceed in parallel after US1
- Polish T109, T111

---

## Parallel Example: User Story 1

```text
# Tests first (all [P]):
Task: "Unit test layerwise summarization in tests/unit/test_layerwise.py"
Task: "Unit test root selection in tests/unit/test_root_selection.py"
Task: "Unit test entity matching in tests/unit/test_entity_matching.py"
Task: "Unit test baseline context builders in tests/unit/test_baselines.py"

# Independent components:
Task: "Implement claim extraction in src/claimsqa/components/claim_extraction.py"
Task: "Implement triple extraction in src/claimsqa/components/triple_extraction.py"
Task: "Implement entity matching in src/claimsqa/components/entity_matching.py"
Task: "Implement B1 in src/claimsqa/methods/flat_rag.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Phase 1 Setup → Phase 2 Foundational
2. Phase 3 US1 on fixtures with fake models (CPU) until T048–T050 pass
3. Kaggle sessions per plan.md "Kaggle Session Workflow": prepare-data, build-corpus, prefetch-pubmed, then `configs/smoke.yaml` (T112) — check graph statistics and projected GPU-hours before launching full Exp 1
4. **STOP and VALIDATE** with quickstart §2–§5

### Incremental Delivery

1. US1 → Experiment 1 results (can start long full runs early, resuming across sessions)
2. US2 → Experiments 2–4 (reuse Exp 1 cache)
3. US3 → plugin path ready for RAPTOR
4. US4 → qualitative analysis tooling for the write-up

---

## Notes

- [P] tasks = different files, no dependencies on incomplete tasks
- Every PAPER prompt is verbatim from contracts/prompts.md; do not edit wording (hash test T010)
- Never give a method or pipeline stage access to `GoldLabel` (T011)
- Any change to P_0/P behaviour beyond the presets must be a new, independently switchable setting (constitution I/II)
