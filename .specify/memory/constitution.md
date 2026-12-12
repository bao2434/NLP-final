<!--
Sync Impact Report
- Version change: 1.1.0 → 1.2.0
- Modified principles:
  III. Reproducibility & Determinism — model revisions no longer have to be pinned in
     the config file. Models may be referenced by repository name; the exact revision
     actually loaded (commit hash) MUST be recorded in the run manifest. Rationale: the
     models used are long-established releases, a weight change would not affect the
     within-account method comparison, and recording what was loaded keeps every run
     auditable. Migration: none (no runs exist yet).
- Added sections: none
- Removed sections: none
- Templates requiring updates: none (templates read the constitution at runtime).
- Follow-up TODOs: none.

Previous amendment
- Version change: 1.0.0 → 1.1.0
- Modified principles:
  I. Faithful Reproduction, Explicit Deviation — `P` definition made precise:
     entity matching = exact equality after deterministic normalization (lowercasing,
     whitespace trimming/collapsing); no embedding threshold, clustering, or fuzzy
     matching; vague "basic heuristic rules" removed. Root selection = original
     top-k claim-relevance roots used directly; no one-hop test summaries, no root
     reranking, no overlap pruning. Changes outside this definition are ablations.
- Added sections: none
- Removed sections: none
- Templates requiring updates: none (templates read the constitution at runtime).
- Follow-up TODOs: none. Both previously open `P` ambiguities are now resolved.
-->

# CLAIMS Biomedical QA Reproduction Constitution

## Core Principles

### I. Faithful Reproduction, Explicit Deviation

The codebase implements two CLAIMS variants plus baselines, and each MUST match its
written definition in `docs/CLAIMS_models_methods_experiments.md`:

- `P_0` (original CLAIMS) MUST follow the ACL 2026 paper (Guan, Huang & Liu, §§3–4,
  Appendices A, E, G, J): question rewriting + HyDE, two-pass claim extraction with
  within-document dedup, one RDF triple per claim with all three sequential fallbacks,
  embedding + UPGMA entity clustering at cosine 0.8 with numeric-entity isolation,
  undirected claim-edge multigraph, top-10 roots with one-hop test summaries,
  reranking and overlap pruning, outermost-to-innermost layerwise summarization,
  K-Means compression above 2,000 tokens, and structured answer extraction.
- `P` (simplified CLAIMS) MUST differ from `P_0` ONLY in entity matching and root
  selection, defined as follows:
  - **Entity matching:** two entity strings are the same node if and only if their
    normalized forms are exactly equal. Normalization is deterministic string
    processing only (lowercasing; surrounding-whitespace trimming and internal
    whitespace collapsing are permitted). Embedding similarity, similarity
    thresholds, clustering, and fuzzy/edit-distance matching MUST NOT be used in `P`.
    The exact normalization steps MUST be listed in config and unit-tested.
  - **Root selection ("no reranking"):** the roots are the top-k claims ranked by their
    original claim-to-question relevance score (the same cross-encoder score stored on
    graph edges in `P_0`), used directly as-is. `P` MUST NOT generate one-hop
    neighborhood test summaries, MUST NOT rerank candidate roots, and MUST NOT apply
    one-hop overlap pruning.
  - Everything downstream (layerwise summarization, compression, QA, answer
    extraction) MUST be identical to `P_0`.
- Baselines B0 (no retrieval), B1 (flat RAG), B2 (reranked claim-only RAG) MUST
  share retrieval, models, prompts for final QA, and answer parsing with `P_0`/`P`.
- Any detail the paper leaves unspecified (e.g., K-Means cluster-count heuristic) or
  that the presentation states ambiguously (e.g., embedding threshold in `P`) MUST be
  recorded as a named, documented decision in config and in the feature spec. Silent
  resolution is forbidden. A variant of `P` that changes entity matching or root
  selection beyond the definition above is a separate ablation, not `P`.
- Character-based (Levenshtein) entity matching MUST NOT be used.

Rationale: the experiment's main claim is the measured effect of the simplifications;
any undocumented deviation invalidates the `P_0` vs `P` comparison.

### II. Controlled Comparison (One Factor at a Time)

- Within a paired comparison, ONLY the factor under study may vary: method arm
  (Exp. 1), QA LLM (Exp. 2), corpus level 1–4 (Exp. 3), or root count k ∈ {5,10,15}
  (Exp. 4).
- Question IDs, subset definition, option-order schedule, corpus snapshot, retrieval
  index and outputs, embedding model, reranker, token budgets, prompts, generation
  settings, and answer parser MUST be identical across compared arms.
- Retrieval outputs SHOULD be computed once and reused across arms that share a
  corpus, so differences cannot arise from retrieval nondeterminism.
- Each additional deviation (e.g., re-adding pruning to `P`) MUST be implemented as a
  separate, independently switchable ablation flag, never bundled with another change.

Rationale: confounded comparisons cannot be attributed to any single design choice.

### III. Reproducibility & Determinism

- All generation MUST use greedy decoding (no sampling) and a fixed, recorded seed.
- Every run MUST be fully described by a versioned, serialized config file (models,
  corpus/index versions, k, thresholds, chunk sizes, budgets, seeds, option
  permutations) together with its run manifest. Models MAY be referenced by repository
  name without a pinned revision; the exact revision actually loaded (commit hash) MUST
  be recorded in the run manifest. No experiment-affecting value may be hard-coded
  outside the config defaults.
- Multiple-choice evaluation MUST support the paper protocol: one original option
  order plus four shuffled orders, with permutations generated from the recorded seed
  and averaged results reported.
- Subsets used for compute reasons MUST be fixed, documented lists of question IDs,
  committed to the repository and reused unchanged across compared methods.
- Data splits, corpus snapshots, and indexes MUST be content-hashed or versioned.

Rationale: results must be re-runnable and auditable by graders and readers.

### IV. No Gold-Answer Leakage (NON-NEGOTIABLE)

- Gold answers and labels MUST NOT be accessible to query rewriting, HyDE, retrieval,
  claim/triple extraction, graph construction, root selection, summarization,
  compression, or final QA.
- Gold labels MAY be loaded only by the scoring module, after the parsed prediction is
  persisted. The code structure MUST enforce this (e.g., a question object passed to
  the pipeline that has no answer field).
- Benchmark questions MUST NOT be inserted into any retrieval corpus.

Rationale: leakage silently inflates accuracy and invalidates every experiment.

### V. Provenance & Observability

For every question and arm, the system MUST persist structured (JSON/JSONL) records of:

- retrieved document IDs, chunk IDs, sources, and ranks;
- claims with `claim_id`, `original_claim`, `triple` (subject/predicate/object),
  `source_document_id`, `retrieved_chunk_id`/span, and fallback/validation flags;
- graph nodes, edges, relevance scores, selected roots and root scores, per-root and
  compressed summaries, and document-level source attribution (`P_0`);
- final prompt, prompt token count, raw model output, parsed option, correctness;
- per-stage latency (retrieval, claim extraction, triple extraction, graph build,
  root selection, summarization, final generation) and end-to-end latency.

Logging MUST be structured and machine-readable; metrics, win/loss tables, and
qualitative case studies MUST be derivable from these records alone without re-running
models.

Rationale: Experiments 1–4 require accuracy, latency, paired analysis, and failure
analysis (bad triples, wrong merges, sparse graphs) that depend on these artifacts.

### VI. Modular, Cacheable Pipeline Stages

- The pipeline MUST be split into stages with explicit typed inputs/outputs: question
  preparation → retrieval → claim extraction → triple extraction → entity
  normalization → graph construction → root selection → layerwise summarization →
  compression → QA → answer extraction → scoring.
- Variant-specific behavior (`P_0` vs `P`, baselines) MUST be selected via strategy
  components (e.g., `EntityMatcher`, `RootSelector`) plugged into shared stages, not by
  duplicating pipelines.
- Expensive LLM stage outputs MUST be cached on disk, keyed by input hash + model +
  prompt version + config, so arms reuse identical upstream artifacts and interrupted
  runs resume without recomputation.
- Model backends (HF transformers / vLLM) MUST sit behind a single generation
  interface so Experiment 2 can swap QA models without touching pipeline code.

Rationale: extraction costs ~240 s/question in the original implementation; caching
and shared stages make the experiments affordable and guarantee upstream equality.

### VII. Verifiable Correctness of Deterministic Logic

- Deterministic components MUST have unit tests: entity normalization and UPGMA
  clustering (incl. numeric isolation), triple parsing and fallback ordering, graph
  layering by shortest-path distance, outer-to-inner processing-once-per-root order,
  overlap pruning, token-budget/compression triggering, option shuffling, answer
  parsing, and accuracy computation.
- LLM-dependent stages MUST have a smoke test runnable on a tiny fixed sample
  (≤5 questions) with a small or mocked model, executed before any full run.
- Prompts MUST be stored as versioned template files, not inline strings.

Rationale: bugs in graph traversal or parsing are invisible in aggregate accuracy and
expensive to discover after GPU-hours are spent.

## Technology Stack & Experimental Constraints

- Language: Python 3.10+, with pinned dependencies (lockfile or exact `requirements`).
- Main LLM: `mistralai/Mistral-7B-Instruct-v0.1` for rewriting, HyDE, claim/triple
  extraction, summarization, final QA, and answer extraction.
- Experiment 2 QA models: Mistral-7B-Instruct, Qwen3-8B, BioMistral-7B (parametric-only
  vs `P`-augmented).
- Embeddings: `BAAI/bge-large-en-v1.5`. Reranker: `BAAI/bge-reranker-v2-gemma`.
  NER fallback: SciSpaCy `en_core_sci_scibert`. Retrieval/chunking: LlamaIndex (BM25,
  vector index, SentenceSplitter). Constrained answer JSON: `lm-format-enforcer`.
- Corpora: Simple Wikipedia (BM25), MedQA textbooks and StatPearls (BM25 + dense, RRF),
  PubMed/PMC (dense; PMC full text via BioC when available); 3 documents per source;
  chunking per the paper (1,000/200 tokens; semantic 0.95 for PMC; MedRAG for
  StatPearls; final ≤1,024-token splits).
- Corpus levels (Exp. 3): L1 Wiki; L2 +textbooks; L3 +StatPearls; L4 +PubMed/PMC.
- Datasets: PubMedQA (500), MedQA (1,273), MMLU Clinical Topics (1,089 across six
  topics). MMLU Validation (123) is used only for tuning/debugging and MUST NOT be
  mixed into reported test totals.
- Metrics: accuracy (%) per dataset/topic/arm; mean and median latency per question
  and per stage; paired per-question win/loss; accuracy-vs-latency trade-off.
- Substituting any model, library, or corpus is a deviation under Principle I and
  MUST be recorded in config and results.
- Model license terms MUST be respected; model weights and licensed corpora MUST NOT
  be committed to the repository.

## Development Workflow & Quality Gates

- Work proceeds through Spec Kit: spec → plan → tasks → implement. Every plan MUST
  include a Constitution Check against Principles I–VII.
- Gate 1 (before any full run): unit tests pass; smoke test passes end-to-end for every
  arm involved; config validated; leakage guard in place.
- Gate 2 (before reporting results): result files contain config hash, model revisions,
  corpus/index versions, seeds, and question-ID list; paired arms are verified to share
  identical retrieval artifacts.
- Results tables MUST be produced by scripts from persisted logs; hand-edited numbers
  are forbidden.
- Reported numbers MUST state whether they come from full datasets or a documented
  subset, and how many option-order runs were averaged.
- Paper timings and GPU-hour figures are reference points only and MUST NOT be reported
  as this project's measurements.

## Governance

- This constitution supersedes ad-hoc conventions for this project. Where it conflicts
  with a feature spec or plan, the constitution wins until amended.
- Amendments MUST be made via `/speckit-constitution`, include a Sync Impact Report, and
  state the rationale and any migration (e.g., re-running affected experiments).
- Versioning follows semantic versioning: MAJOR for removing or redefining a principle
  or changing the `P_0`/`P` definitions; MINOR for adding a principle/section or
  materially expanding guidance; PATCH for clarifications and wording.
- Every plan, task list, and code review MUST verify compliance; violations require an
  explicit, justified entry in the plan's Complexity Tracking table.
- Methodological reference documents: `docs/CLAIMS_models_methods_experiments.md` and
  `docs/2026.acl-long.743.pdf`.

**Version**: 1.2.0 | **Ratified**: 2026-12-09 | **Last Amended**: 2026-12-10
