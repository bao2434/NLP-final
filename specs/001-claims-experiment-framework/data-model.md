# Data Model: CLAIMS Experiment Framework

All entities are immutable pydantic models serialized to JSON. IDs are strings. Hashes are
SHA-256 hex. "→" marks a reference to another entity.

## Question (gold-free)

| Field | Type | Rules |
|---|---|---|
| `qid` | str | `{dataset}:{index:04d}`, index = 0-based position in the pinned source file (no shuffling); unique |
| `index` | int | position in file order |
| `source_id` | str | the dataset's own identifier (kept for traceability) |
| `dataset` | enum `pubmedqa` \| `medqa` \| `mmlu` \| `mmlu_val` | |
| `topic` | str \| null | MMLU subject; null otherwise |
| `text` | str | non-empty |
| `options` | dict[letter → str] | 3 (PubMedQA) or 4–5 options, letters contiguous from `A` |

No answer field exists on this type (constitution IV, FR-005).

## GoldLabel (scorer-only)

| Field | Type | Rules |
|---|---|---|
| `qid` | str | → Question |
| `answer_text` | str | the correct option's text (order-independent) |

Loaded only by `eval.scoring`; a unit test asserts no pipeline module imports it.

## OptionOrdering

| Field | Type | Rules |
|---|---|---|
| `qid` | str | → Question |
| `index` | int 0–4 | 0 = original order |
| `permutation` | list[str] | original letters in new display order; distinct per index |
| `seed` | int | run seed used |

## WorkUnit

Key = (`qid`, `ordering_index`). The view passed to methods (`WorkUnitView`) contains the question
with options relabeled per ordering, plus `PreparedQuery` and `RetrievalResult`.

## PreparedQuery

| Field | Type | Notes |
|---|---|---|
| `rewritten_question` | str | LLM rewrite |
| `hyde_choice` | str | letter chosen by HyDE (never compared to gold) |
| `hyde_explanation` | str | |
| `query_text` | str | rewritten + options + explanation |
| `query_hash` | str | SHA-256 of `query_text` |

## Corpus / CorpusLevel / Chunk

- **Corpus**: `source` (`wiki_simple` \| `textbooks` \| `statpearls` \| `pubmed`), `version`,
  `content_hash`, `chunking` (params), `index_paths`.
- **CorpusLevel**: `L1`={wiki_simple}, `L2`=L1+textbooks, `L3`=L2+statpearls, `L4`=L3+pubmed.
- **Chunk**: `chunk_id` (`{source}:{doc_id}:{n}`), `doc_id`, `source`, `title`, `text`,
  `char_span` [start, end] in document, `n_tokens` (≤1,024).

## RetrievalResult

| Field | Type | Rules |
|---|---|---|
| `query_hash` | str | → PreparedQuery |
| `corpus_level` | enum L1–L4 | |
| `hits` | list[RetrievedChunk] | ≤ 3 documents per source in level |
| `pubmed_status` | `ok` \| `cached` \| `failed` \| `not_in_level` | `failed` blocks all arms for the unit |

**RetrievedChunk**: `chunk_id`, `doc_id`, `source`, `rank` (per source, 1-based), `score`,
`fused_rank` (RRF where applicable), `text`.

All arms of a work unit receive the same RetrievalResult (FR-007, SC-004).

## Claim

| Field | Type | Rules |
|---|---|---|
| `claim_id` | str | `{chunk_id}#c{n}`; stable given cached extraction |
| `text` | str | atomic, decontextualized |
| `source_document_id` / `retrieved_chunk_id` | str | → Chunk |
| `extraction_pass` | 1 \| 2 | 2 = verification gleaning |
| `triple` | Triple \| null | null if all fallbacks failed → claim excluded from graph |
| `relevance` | float \| null | cross-encoder score vs question (filled when scored) |

**Triple**: `subject`, `predicate`, `object` (non-empty strings), `method`
(`direct` \| `repair` \| `entity_relation` \| `scispacy`), `raw_outputs` (list[str]).
Fallbacks applied strictly in that order; `scispacy` sets predicate `associated`.

## Entity

| Field | Type | Rules |
|---|---|---|
| `entity_id` | str | canonical id |
| `canonical` | str | representative surface form |
| `surface_forms` | list[str] | ≥1 |
| `matcher` | `upgma` \| `exact_norm` | |
| `is_numeric` | bool | >50% numeric chars; never merged under `upgma` |

`exact_norm` (P): key = `" ".join(s.lower().split())`; equal keys ⇔ same entity.
`upgma` (P_0): average-linkage clustering of bge-large embeddings, cosine ≥ 0.8; representative =
most frequent surface form (ties → shortest, then lexicographic).

## LocalGraph

Undirected multigraph. Nodes → Entity. Edges = `ClaimEdge {edge_id=claim_id, u, v, claim_id,
relevance}`. Parallel edges allowed. Self-loops (subject≡object after matching) kept as edges but
ignored for layering. Serialized as node list + edge list.

## RootSelection

| Field | Type | Notes |
|---|---|---|
| `strategy` | `paper` \| `topk` | P_0 / P |
| `k` | int ≥ 1 (default 10) | P_0: initial candidates; P: number of roots |
| `candidates` | list[{claim_id, relevance}] | top-k by relevance |
| `test_summaries` | list[{claim_id, summary, rerank_score}] | `paper` only (Prompt 4) |
| `pruned` | list[claim_id] | `paper` only (one-hop neighbors of a higher-ranked kept root) |
| `roots` | list[{claim_id, score, rank}] | final order; `paper`: ≤ k, never refilled |

Neighborhood of a claim edge = claims sharing an endpoint entity. If fewer than k claims exist,
all are candidates and the unit is flagged `fewer_than_k_roots`.

## RootSummary

One per (root, unit); computed independently per root (no sharing between roots).

| Field | Notes |
|---|---|
| `root_claim_id` | → Claim |
| `layers` | list of claim_id lists; layer 0 = root; layer i = claims exactly i hops away over the whole reachable component |
| `node_summaries` | claim_id → text; outermost layer = original claim text (no LLM call); every other claim summarized once with Prompt 5 from its outer-adjacent summaries |
| `compression_events` | list[{layer, claim_id, n_in, n_clusters, tokens_before, tokens_after, rounds}] |
| `stats` | {component_claims, n_layers, prompt5_calls, compression_calls, seconds} |
| `summary` | layer-0 output = the root's final summary |

Cache key: (graph hash, root claim id, settings, prompt hashes) — reused across k values (Exp 4).

## MethodOutput

| Field | Type | Rules |
|---|---|---|
| `method` | str | registered name |
| `settings_hash` | str | |
| `context` | str | may be empty (B0) |
| `context_tokens` | int | ≤ `qa.max_context_tokens` (truncation flagged) |
| `artifacts` | dict[str, JSON] | method-specific (claims, graph, roots, summaries, tree...) |
| `attribution` | list[doc_id] | P_0; optional for others |
| `flags` | list[str] | e.g. `empty_graph`, `truncated`, `fewer_than_k_roots` |
| `stage_timings` | dict[str, float] | seconds |

## PredictionRecord (one JSONL line; checkpoint unit)

Key: (`run_id`, `qid`, `ordering_index`, `arm`, `qa_model`) — unique.

| Field | Notes |
|---|---|
| key fields above | |
| `dataset`, `topic` | |
| `retrieval_ref` | query_hash + corpus_level |
| `method_output_ref` | pointer to artifact file (`artifacts/{arm}/{qid}__{ord}.json`) |
| `prompt`, `prompt_tokens` | final QA prompt |
| `raw_output` | QA model text |
| `extraction_raw`, `parsed_option` | letter or null |
| `parsed_option_original` | mapped back to original letter |
| `correct` | bool — written by scorer pass only |
| `latency` | dict stage → seconds, plus `end_to_end` |
| `tokens` | dict stage → {in, out} |
| `cache_hits` | list of stages served from cache |
| `status` | `done` \| `failed_retrieval` \| `error` (+ `error_message`) |

## WorkPlan / PlanItem

**WorkPlan** (JSON, see contracts/work-plan.md): `plan_version` (=1), `plan_id`, `member` (unique
within plan_id), `description`, `base_config`, `config_overrides`, `required_accelerator`, `schedule`
(`ordering_rounds` | `item_order`), `orderings` (1 | 5), `required_inputs`, `items`, `estimate`.

**PlanItem**: `experiment` (config path), `dataset` (must be in that experiment's datasets),
`range` `[start, end)` over question indices in file order (`0 ≤ start < end ≤ N`), or `ids` (explicit
list of qids), or `subset` (path to a committed qid list file). Items of one plan must not overlap for the same (experiment, dataset).

Resolution: `resolve(plan) -> list[(run_config, qids)]`; the resolved qid list is written in full
into the manifest (`shard.qids`) and hashed. Records gain `member` (str) and manifests gain `plan_id`, `member`,
`shard` = {dataset, selector (`range`, `ids` or `subset`, as given in the plan item), qid_list_hash}. Merge key for compatibility = config hash computed
with shard fields removed.

## RunManifest

`run_id`, `experiment`, `created_at`, `resolved_config` (full), `config_hash`, `models`
(id, revision, precision, quantization), `corpus_versions`, `index_hashes`, `question_list_hash`,
`question_count`, `orderings` (count, seed), `seed`, `code_version` (package version + git hash if
available), `deviations` (list of strings, e.g. "4-bit AWQ", "Qwen3 thinking disabled"),
`sessions` (list of {start, end, units_completed}).

## Experiment (config)

`name`, `datasets`, `question_list` (`full` or subset file), `corpus_level`, `arms`
(list[{name, method, settings}]), `qa_models`, `k`, `orderings` (1 | 5), `varied_factor`
(`arm` | `qa_model` | `corpus_level` | `k`), `variants` (expansion of the varied factor).

## Report

Derived only from PredictionRecords + manifest: accuracy by (arm/variant, dataset, topic, ordering,
averaged), parse-failure counts, retrieval-failure counts, latency mean/median per stage,
pairwise win/loss matrices, P_0−P paired differences, accuracy-vs-latency table, coverage
(`complete` or `partial n/N`).

## State transitions

WorkUnit per arm: `pending → context_done → answered → scored`; retrieval failure:
`pending → failed_retrieval` (terminal for the run unless `--retry-failed`). Run: `created →
running ↔ paused (session ended) → complete`.
