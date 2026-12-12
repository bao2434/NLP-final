# Feature Specification: CLAIMS Experiment Framework

**Feature Branch**: `001-claims-experiment-framework`

**Created**: 2026-12-09

**Status**: Draft

**Input**: User description: "i want to code to run experiment specified above, also design the code so that i could add more method like RAPTOR as well"

**Reference documents**: `docs/CLAIMS_models_methods_experiments.md` (method and experiment definitions),
`docs/2026.acl-long.743.pdf` (original CLAIMS paper), `.specify/memory/constitution.md` v1.1.0.

## Clarifications

### Session 2026-12-09

- Q: What hardware will the experiments mainly run on? → A: Kaggle notebooks (GPU sessions with time limits). Code and data are uploaded as Kaggle datasets and copied into the working directory; the notebook calls a command-line-style `main` entry point with arguments.
- Q: How should PubMed abstracts and PMC full text be obtained on Kaggle? → A: Use the paper's online services (GLKB dense search, BioC full text) once per distinct query (one per question and option ordering, per the later ordering clarification), persist the results, and reuse them offline thereafter (results can be uploaded as a Kaggle dataset).
- Q: How many questions per dataset should the reported results use? → A: Full datasets by default; results and checkpoints are saved continuously so runs are continued across many sessions. Subsets remain available but optional.
- Q: For the five option orderings, should the context be built once per question or rebuilt per ordering? → A: Rebuilt per ordering — the full pipeline (rewriting, HyDE, retrieval, claim/triple extraction, graph, summarization, QA) runs separately for each ordering, because the option order changes the query and therefore retrieval, claims, and graph.
- Q (2026-12-09, follow-up): How will the experiments be executed by the team? → A: Four members each run on their own Kaggle account; each receives a JSON work plan naming the experiments and the dataset portion to run; the split is balanced by experiment and dataset size; outputs are merged afterwards.
- Q: At what numeric precision should the 7–8B models run on Kaggle's GPUs? → A: 4-bit quantization (e.g., AWQ/GPTQ) for all 7–8B generative models, recorded as a deviation from the paper's full-precision setup.

## User Scenarios & Testing *(mandatory)*

The primary user is the **researcher** (project team member) who runs biomedical QA experiments,
compares methods, and writes up results. A secondary user is the **method author** who adds a new
context-construction method (e.g., RAPTOR) to compare against CLAIMS.

### User Story 1 - Run Experiment 1: compare all methods on biomedical QA (Priority: P1)

The researcher selects Experiment 1, a dataset (PubMedQA, MedQA, or MMLU Clinical Topics) and either
the full dataset or a fixed question subset, and launches one run. The system evaluates every method
arm — B0 (no retrieval), B1 (flat RAG), B2 (reranked claim-only RAG), `P_0` (original CLAIMS), and `P`
(simplified CLAIMS) — with the same questions, retrieval results, base model (Mistral-7B-Instruct-v0.1),
root count k = 10, and decoding settings. It produces an accuracy and latency report per method and
dataset, plus a paired `P_0` vs `P` comparison.

**Why this priority**: Experiment 1 is the headline result of the project and exercises every
pipeline component; the other experiments are variations of it.

**Independent Test**: Run Experiment 1 on the fixed 15-question smoke sample (5 MMLU, 5 MedQA,
5 PubMedQA); confirm that all
five arms produce a parsed answer per question, an accuracy table, latency statistics, and complete
per-question records.

**Acceptance Scenarios**:

1. **Given** prepared corpora and a fixed question-ID list, **When** the researcher launches
   Experiment 1, **Then** every arm answers every question in the list and a results report is
   written containing accuracy (%) per arm and dataset, and mean and median latency per question.
2. **Given** a completed Experiment 1 run, **When** the researcher opens the results, **Then** the
   report includes a question-level win/loss table between each pair of arms and the paired
   accuracy difference and latency difference between `P_0` and `P`.
3. **Given** multiple-choice datasets, **When** the run is configured with the paper protocol,
   **Then** each question is answered under the original option order and four seeded shuffled
   orders, and averaged accuracy is reported alongside the single-order result.
4. **Given** `P_0` and `P` in the same run, **When** their records for the same question and
   option ordering are compared,
   **Then** their retrieved documents, extracted claims, and extracted triples are identical, and
   they differ only in entity matching and root selection.

---

### User Story 2 - Run Experiments 2, 3, and 4 as configured variations (Priority: P2)

The researcher runs the remaining planned experiments on MMLU Clinical Topics by changing only the
factor under study:

- **Experiment 2 (model generality)**: Mistral-7B-Instruct, Qwen3-8B, and BioMistral-7B each answer
  questions with no context (parametric only) and with the context produced by `P`.
- **Experiment 3 (corpus scale)**: `P` with Mistral-7B-Instruct-v0.1 and k = 10, at corpus levels
  1 (Simple Wikipedia), 2 (+ medical textbooks), 3 (+ StatPearls), and 4 (+ PubMed/PMC).
- **Experiment 4 (root count)**: `P` with Mistral-7B-Instruct-v0.1 on the full corpus with
  k ∈ {5, 10, 15}, reporting accuracy and latency.

**Why this priority**: These experiments complete the planned study but depend on the pipeline built
for Story 1.

**Independent Test**: Run each experiment on a 5-question MMLU sample and confirm that the report
contains one row per level of the varied factor and that all other settings recorded in the run
manifest are identical across rows.

**Acceptance Scenarios**:

1. **Given** Experiment 2, **When** it runs, **Then** for each of the three models the report shows
   parametric-only accuracy, `P`-augmented accuracy, and the gain, and the `P` context given to all
   three models for a question is identical.
2. **Given** Experiment 3, **When** it runs, **Then** each corpus level retrieves only from the sources
   in that level, and the report shows accuracy per level on the same questions.
3. **Given** Experiment 4, **When** it runs, **Then** the report shows accuracy, mean and median
   end-to-end latency, and per-stage latency for each k.
4. **Given** that the claims for a question were already extracted in an earlier run with identical
   inputs and settings, **When** another experiment needs them, **Then** they are reused rather
   than regenerated, and the reuse is recorded.

---

### User Story 3 - Add a new method such as RAPTOR without changing existing code (Priority: P3)

The method author adds a new context-construction method (for example RAPTOR, which builds a tree of
recursive cluster summaries over retrieved chunks). The author implements only the method's own
context-building logic, registers it under a new method name, and declares the settings it accepts.
The new method can then be selected in any experiment alongside B0, B1, B2, `P_0`, and `P`. It reuses
the shared question set, retrieval results, final QA step, answer parsing, scoring, logging, and
reporting.

**Why this priority**: This is an explicit user requirement and protects the investment in the
framework, but it delivers value only once the core experiments run.

**Independent Test**: Add a trivial example method (for example, "concatenate the top-3 retrieved
chunks") by creating new method files and registering it, without editing any existing method,
experiment runner, scoring, or reporting file. Run Experiment 1 with the new method as an extra arm
and confirm it appears in the results with complete records.

**Acceptance Scenarios**:

1. **Given** a new method registered under a unique name, **When** the researcher lists available
   methods, **Then** the new method appears with its declared settings.
2. **Given** a new method added to an experiment's arm list, **When** the experiment runs, **Then**
   the new method receives the same questions and retrieval results as every other arm and its
   results appear in the same report format.
3. **Given** a new method that needs its own intermediate artifacts (for example, a summary tree),
   **When** it runs, **Then** it can save those artifacts in the per-question records and reuse the
   shared caching facility.
4. **Given** a method name that is misspelled or not registered, **When** an experiment is launched,
   **Then** the run stops before any model is loaded, with a message listing the valid method names.

---

### User Story 4 - Inspect evidence and failures for qualitative analysis (Priority: P4)

The researcher opens the saved records for a single question and arm to see what happened: retrieved
documents and their ranks, extracted claims with their source document and chunk, triples and which
fallback produced them, the entity graph, the selected roots and scores, the per-root summaries, the
final prompt, the raw model output, the parsed answer, and correctness. The researcher can filter
questions where one arm is right and another is wrong to find multi-hop successes and failures.

**Why this priority**: Qualitative analysis is part of the planned evaluation but is built on the
records that Stories 1–3 already produce.

**Independent Test**: After a 5-question run, produce a readable trace for one question and a list
of questions where `P_0` is correct and `P` is wrong (or vice versa).

**Acceptance Scenarios**:

1. **Given** a completed run, **When** the researcher requests the trace for a question and arm,
   **Then** every stage's inputs and outputs listed above are shown, linked by claim and document IDs.
2. **Given** two arms in a completed run, **When** the researcher requests disagreements, **Then**
   the system lists the question IDs where exactly one arm is correct.

---

### User Story 5 - Split the experiments across four team members' Kaggle accounts (Priority: P2)

The team (4 members, each with their own Kaggle account and GPU quota) divides the full workload.
Each member receives a JSON work plan that states which experiments, which datasets, and which
portion (question shard) of each dataset their account runs. Each member runs only their plan,
across as many sessions as needed. When all members finish, their outputs are merged into one
result set and the reports are produced as if a single account had run everything.

**Why this priority**: The full workload (full datasets × 5 orderings) far exceeds one Kaggle
account's quota; splitting is required to execute Experiments 1–4 at all.

**Independent Test**: Generate 4 plans for the fixture data, run each plan with fake models into
separate output directories, merge them, and confirm the merged report equals the report of a
single run over all fixture questions.

**Acceptance Scenarios**:

1. **Given** a member's plan file, **When** the member launches a run with it, **Then** only the
   listed experiments, datasets and question shards are processed, and every record names the
   member.
2. **Given** the 4 team plans, **When** their shards are checked, **Then** together they cover every
   question of every experiment exactly once and each carries 25% ± 5% of the estimated workload.
3. **Given** a plan with 5 orderings, **When** the member runs it, **Then** ordering 0 is completed
   for all plan items before ordering 1 starts, so single-order results are available early.
4. **Given** the 4 members' outputs, **When** they are merged, **Then** the merge fails if shards
   overlap, are missing, or if configuration, prompts or corpus versions differ; if members'
   recorded model versions differ, the merge proceeds with a warning that is also stated in the
   report; otherwise it produces one combined run per experiment that reports normally.

---

### Edge Cases

- **Malformed triple output**: the three sequential fallbacks (repair, entity-then-relation,
  biomedical NER with relation `associated`) are attempted in order; if all fail, the claim is kept
  out of the graph, the failure is flagged in the records, and the run continues.
- **Empty or disconnected graph**: if no triples survive, or fewer claims than k exist, the method
  uses the claims available (possibly zero); the question is still answered and the condition is
  flagged.
- **Unparseable final answer**: the question is scored as incorrect, the raw output is kept, and the
  parse failure is counted in the report.
- **Context over the token budget** (method-specific):
  - `P_0` and `P`: graph-based summarization can produce content that overflows the context
    window, both inside layerwise summarization (incoming summaries above 2,000 tokens) and in the
    final concatenation of root summaries (above the QA context budget). In both places the texts
    are embedded, clustered with K-Means in embedding space, each cluster is summarized, and this is
    repeated recursively until the content fits; only if the round limit is reached is the context
    cut and flagged.
  - B1: retrieved chunks are kept in descending relevance score and the lowest-scoring whole chunks
    are dropped until the context fits.
  - B2: same as B1, but the units dropped are individual claims (lowest relevance first).
- **External source unavailable** (online PubMed search or PMC full-text service, or Kaggle
  internet disabled): if saved results exist for the question, they are used and no network call
  is made; otherwise the system retries a bounded number of times, then marks the question's
  PubMed retrieval as failed in the records and stops before any arm is evaluated for that
  question, so arms never see different retrieval results. Missing PubMed results are reported
  as a count in the run report.
- **Option orderings with different evidence**: because each ordering is retrieved and processed
  independently, two orderings of the same question may produce different claims and graphs; this
  is expected, and records keep each ordering's artifacts separately. Where an upstream step's
  inputs happen to be identical across orderings (e.g., a retrieved chunk already processed),
  its cached output is reused.
- **Quantized model unavailable** (no 4-bit build of a required model can be loaded): the
  run stops when that model is loaded, before any work unit uses it, with a message naming the
  model; substituting a
  different build is allowed only through configuration and is recorded in the manifest.
- **Article not in PMC**: only the abstract is used; this is normal, not a failure.
- **Interrupted run**: relaunching the same run resumes from the last completed question and stage
  without recomputing cached results and without duplicating records.
- **Kaggle session ends or times out mid-run**: progress (records and caches) is written
  incrementally to the writable output directory so that, after the outputs are saved and
  re-attached in a new session, the run resumes from where it stopped.
- **Wrong Kaggle accelerator**: if the session does not have the accelerator required by the run
  (default: 2× T4), the run stops before loading any model and states what was found; it can be
  overridden only through configuration, which is recorded as a deviation.
- **Read-only input location**: uploaded code and data live in a read-only input location; the
  system never writes there and works from the copied working directory and its output directory.
- **Numeric entities**: in `P_0`, entity strings that are more than half numeric characters are never
  merged with other entities.
- **PubMedQA answer options**: Yes/No/Maybe questions follow the same option-order protocol as
  other datasets (three options shuffled).
- **Gold answer leakage**: any attempt by a method to read the gold answer before scoring is
  structurally impossible and is covered by a test.

## Requirements *(mandatory)*

### Functional Requirements

**Data and corpora**

- **FR-001**: System MUST load PubMedQA (500), MedQA (1,273), and MMLU Clinical Topics (1,089 across
  Anatomy 135, College Biology 144, Professional Medicine 272, Clinical Knowledge 265, College
  Medicine 173, Medical Genetics 100) into one common question format, and MUST verify these counts.
- **FR-002**: System MUST support MMLU Validation (123) as a separate development set that is never
  counted in reported test results.
- **FR-003**: By default, runs MUST cover the full dataset (all test questions). System MUST also
  support optional fixed question subsets defined as stored lists of question IDs, and MUST record
  the question list used in every run.
- **FR-003a**: Runs MUST process questions in a fixed, recorded order and checkpoint after every
  completed question and arm, so a full-dataset run can be continued over any number of sessions
  by relaunching with the same run identifier.
- **FR-003b**: System MUST report run progress (questions completed per arm and option order,
  remaining count) and MUST be able to produce an interim report from completed questions only,
  clearly labeled as partial with its coverage.
- **FR-004**: System MUST prepare and version the retrieval corpora (Simple Wikipedia, medical
  textbooks, StatPearls, PubMed abstracts with PMC full text where available) with the chunking
  rules from the reference document, and MUST support corpus levels 1–4.
- **FR-005**: Gold answers MUST be unavailable to every step before scoring.

**Shared pipeline**

- **FR-006**: System MUST prepare each question with question rewriting and a hypothetical
  candidate-answer explanation, and build the retrieval query from the rewritten question, answer
  options, and explanation, without using the gold answer.
- **FR-007**: System MUST retrieve 3 documents per source with the per-source retrieval method in the
  reference document (keyword search for Simple Wikipedia; keyword + dense with rank fusion for
  textbooks and StatPearls; dense search for PubMed) and MUST store retrieval results so all arms
  of a comparison use the identical results.
- **FR-007a**: PubMed retrieval MUST use the paper's online services (dense search over PubMed
  abstracts; PMC full text by PubMed identifier when available). For each (question, option
  ordering) the prepared query (rewrite, HyDE explanation, query text) and its PubMed results,
  including fetched and chunked full text, MUST be produced at most once and persisted, keyed by
  (question ID, ordering); later runs MUST reuse the saved prepared query instead of regenerating
  it and MUST use the saved results without network access. A separate
  retrieval-only mode MUST allow fetching and saving PubMed results for a question list ahead of
  the experiments.
- **FR-008**: System MUST provide a shared final QA step (context + question + options) with greedy
  decoding and a shared answer-extraction step that produces a structured selected option.
- **FR-009**: System MUST score predictions only after they are saved, and compute accuracy per arm,
  dataset, and MMLU topic.

**Methods**

- **FR-010**: System MUST implement B0 (no context; the QA prompt omits the context line), B1 (all
  retrieved chunks reranked against the question; the top `top_k_chunks`, default 5, concatenated
  as the context), and B2 (shared extracted claims reranked against the question; the top
  `top_n_claims`, default 30, listed as the context; no graph). Both values are hyperparameters.
- **FR-011**: System MUST implement `P_0` as defined in constitution Principle I and reference
  document §4, using the paper's prompts: two-pass claim extraction with within-document
  deduplication; one triple per claim with the three fallbacks; embedding-based average-linkage
  entity clustering at 0.8 with numeric isolation; undirected claim-edge multigraph with relevance
  scores; top-k candidate roots (k default 10) with one-hop test summaries, reranking, and pruning
  of one-hop neighbors of higher-ranked roots **without refilling** (so fewer than k roots may
  remain); for each remaining root independently, layerwise summarization over its entire
  reachable component, **starting at the second-outermost layer** (outermost claims keep their
  original text) and moving inward, each claim summarized once per root from its adjacent
  outer-layer summaries; recursive K-Means compression above 2,000 tokens; root summaries
  concatenated in root order with recursive K-Means compression if the result exceeds the QA
  context budget; document-level source attribution.
- **FR-012**: System MUST implement `P` identically to `P_0` except: entities match only when their
  normalized strings (lowercased, whitespace trimmed and collapsed) are exactly equal; and roots are
  the top-k claims by original relevance score, used directly, with no test summaries, no root
  reranking, and no overlap pruning.
- **FR-013**: Every value the paper leaves unspecified (for example, how the number of compression
  clusters is estimated) MUST be a named, documented setting with a stated default.
- **FR-014**: Root count k MUST be configurable (at least 5, 10, 15).

**Extensibility**

- **FR-015**: Methods MUST be selectable by name from a registry; adding a method MUST require only
  adding new files and a registration, with no edits to existing methods, the experiment runner,
  scoring, or reporting.
- **FR-016**: Every method MUST receive the same inputs (question without gold answer, options,
  shared retrieval results, shared model access, its own settings) and MUST return a context plus
  optional method-specific artifacts and stage timings in a common format.
- **FR-017**: Methods MUST be able to reuse shared building blocks (retrieval, claim extraction,
  triple extraction, embedding, reranking, summarization, compression, caching) without copying
  them.
- **FR-018**: Variant behaviors (entity matching, root selection, and future options such as
  re-adding overlap pruning to `P`) MUST be independently switchable so each can be run as a
  separate ablation.
- **FR-018a**: All 7–8B generative models (Mistral-7B-Instruct-v0.1, Qwen3-8B, BioMistral-7B) MUST
  run with 4-bit weight quantization by default. The quantization method and the exact quantized
  model identifier and the revision actually loaded (commit hash resolved at load time; no
  pinning is required in configuration) MUST be recorded in every run manifest and stated in reports as a
  deviation from the paper. All arms and experiments being compared MUST use the same
  quantization setting. Precision MUST remain a configurable setting so full-precision runs are
  possible on larger hardware.
- **FR-019**: The QA model (backbone) MUST be selectable by name so Experiment 2 swaps it without
  changing method code, and the same `P` context MUST be reusable across QA models. Only
  Experiment 2 varies the QA model; Experiments 1, 3 and 4 use the paper's default backbone
  (Mistral-7B-Instruct-v0.1) for every method, both for building contexts and for answering.

**Experiments and runs**

- **FR-020**: System MUST define Experiments 1–4 as run configurations that fix all settings except
  the factor under study, matching the tables in the reference document §7.
- **FR-021**: Every run MUST be fully described by one saved configuration and a manifest recording
  model identifiers and revisions, corpus and index versions, seeds, option permutations, question-ID
  list, and settings.
- **FR-022**: System MUST support the five-order multiple-choice protocol (original + four seeded
  shuffles) and a single-order mode. In the five-order protocol, each ordering is a separate
  pipeline instance: question rewriting, HyDE, retrieval, claim and triple extraction, graph
  construction, root selection, summarization, and QA are all run with that ordering's options.
  Within one ordering, all arms MUST share the same retrieval results (FR-007). Caches and
  checkpoints MUST be keyed by (question, ordering), and each ordering is a resumable unit.
  Reports MUST give accuracy per ordering and averaged over orderings.
- **FR-023**: System MUST cache expensive intermediate results keyed by their inputs and settings
  and reuse them across arms and experiments. Records and caches MUST be written incrementally (at
  least after every question) so work survives a session timeout, interrupted runs MUST resume
  without duplicate or missing records, and the output directory MUST be self-contained so it can
  be saved and re-attached as input to a later session to resume or regenerate reports.
- **FR-024**: System MUST validate configurations (method names, model names, corpus level, k,
  dataset) before loading any model.
- **FR-024a**: System MUST expose a single command-line-style entry point (`main`) that accepts its
  arguments (experiment, config file, dataset, subset, methods, output directory, resume, etc.)
  either from the command line or as an argument list passed by a notebook cell, with identical
  behavior in both cases.
- **FR-024b**: Input (code, datasets, corpora, indexes, model locations) and output (records,
  caches, reports) directories MUST be configurable paths, so the same code runs locally and on
  Kaggle, where inputs are read-only and outputs go to the writable working directory.
- **FR-024c**: Before loading any model, the system MUST check the GPU accelerator against the run's
  requirement (default: 2× Tesla T4) and stop with a clear message on mismatch, unless overridden in
  configuration (recorded as a deviation). The detected hardware and backend MUST be recorded in
  the manifest.

**Records and reporting**

- **FR-025**: For every question, arm, and option order, the system MUST persist: retrieved document
  and chunk IDs with ranks; claims with IDs, text, triple, source document, chunk, and fallback
  flags; graph nodes and edges; roots and scores; summaries; final prompt and its size; raw output;
  parsed option; correctness; per-stage and end-to-end latency; token counts.
- **FR-026**: System MUST generate results reports from saved records only: accuracy tables, mean
  and median latency, per-stage latency, pairwise win/loss tables, accuracy vs latency, and paired
  `P_0` vs `P` differences.
- **FR-027**: System MUST produce a per-question trace and a list of disagreement questions between
  two arms (Story 4).
- **FR-028**: Reports MUST state whether results come from full datasets or a named subset, and how
  many option orders were averaged.

**Quality**

- **FR-029**: Deterministic components (entity normalization and clustering, triple parsing and
  fallback order, graph layering and processing order, root selection and pruning, compression
  triggering, option shuffling, answer parsing, scoring) MUST have automated tests.
- **FR-030**: A smoke test MUST run every registered method end-to-end on a tiny fixed sample using
  a small or stand-in model (SC-002), before full runs.

**Team execution**

- **FR-031**: System MUST accept a JSON work plan (schema in the plan's work-plan contract) listing
  items of (experiment, dataset, question shard) for one member, and run exactly those items.
- **FR-032**: Every question MUST have a stable ID derived from its position in the pinned source
  file (`{dataset}:{index}`, index 0-based in file order, no shuffling). A member's portion MUST be
  specified in the plan either as ID ranges or as explicit ID lists, every record MUST carry the
  question ID, and shards MUST keep all arms and all option orderings of a question on the same account, and
  MUST keep Experiments 2–4 for a question on the account that runs Experiment 1 for it.
- **FR-033**: System MUST provide a command that generates balanced plans for N members from a
  workload cost model (default weights, or weights measured in a smoke run).
- **FR-034**: With the default round schedule, the runner MUST finish ordering i for every plan item
  before starting ordering i+1.
- **FR-035**: System MUST merge outputs from several members into one run per experiment, rejecting
  overlapping or missing shards and any mismatch in configuration (except shard fields), prompt
  versions, or corpus versions. Differences in the recorded model revisions MUST NOT block the
  merge; they MUST be reported as a warning in the merge output and in the report.

### Key Entities

- **Question**: dataset, question ID, MMLU topic if any, question text, answer options. The gold
  answer is stored separately and joined only at scoring.
- **Corpus / Corpus Level**: a versioned set of sources and chunks; levels 1–4 are named subsets.
- **Retrieval Result**: for a question and corpus level, the ranked documents and chunks per source.
- **Claim**: atomic, decontextualized statement with claim ID, source document and chunk, triple,
  fallback flags, and relevance score.
- **Entity**: a graph node, with its surface forms and the matching rule that merged them.
- **Local Graph**: entities as nodes and claims as undirected, parallel-capable edges.
- **Root / Root Summary**: a selected claim of interest with score and its layerwise summary.
- **Method**: a named context-construction strategy with declared settings (B0, B1, B2, `P_0`, `P`,
  future RAPTOR).
- **Method Output**: context text, method-specific artifacts, stage timings.
- **Experiment**: a named configuration fixing all settings and listing the arms and the varied
  factor.
- **Run / Run Manifest**: one execution of an experiment with its full recorded settings.
- **Prediction Record**: per question, arm, and option order — prompt, raw output, parsed option,
  correctness, latencies, token counts.
- **Report**: aggregate tables and comparisons derived from prediction records.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The researcher can launch any of Experiments 1–4 with a single command or
  configuration choice and receive a complete results report with no manual steps between
  launching and the report.
- **SC-002**: On the GPU smoke sample of 15 questions (5 each from MMLU, MedQA and PubMedQA; one
  option ordering), all registered methods complete end-to-end and every question has a complete
  record; with the stand-in models, the fixture smoke run completes end-to-end on CPU. No time
  limit is set for either run.
- **SC-003**: At any point in a multi-session run, the researcher can see how many questions are
  done and produce a partial report without loading any model.
- **SC-004**: For every pair of arms in a run, retrieved documents are identical for 100% of
  (question, option ordering) pairs; for `P_0` vs `P`, extracted claims and triples are also
  identical for 100% of those pairs.
- **SC-005**: A new method (the trivial example in Story 3) can be added and included in an
  experiment by editing zero existing files other than an optional registration list.
- **SC-006**: 100% of reported numbers can be regenerated from saved records without running any
  model.
- **SC-007**: A run interrupted at any point — including any experiment spanning several Kaggle
  sessions — resumes and finishes with no duplicated and no missing question records, loses at most
  the one question in progress, and does not recompute cached extraction results.
- **SC-008**: The per-question trace lets the researcher identify the source document of any claim
  used in a final context.
- **SC-009**: The four team plans each carry 25% ± 5% of the estimated workload and together cover
  100% of (experiment, question) pairs exactly once.
- **SC-010**: A merged report from four members' outputs is identical to the report a single
  account would produce for the same records.

## Assumptions

- **RAPTOR is not implemented in this feature.** The feature delivers the extension point and
  proves it with a trivial example method; RAPTOR itself is future work and would be added as a
  new method under Story 3.
- Experiments run in Kaggle GPU notebooks (limited GPU memory per device, session time limits,
  weekly GPU quota). Code and data are uploaded as Kaggle datasets, copied to the working
  directory, and the notebook calls `main` with arguments. Full-benchmark runs are the default
  and will take many GPU-hours (the paper reports about 285 s per question for its original
  implementation), multiplied by five when the five-ordering protocol is used, because each
  ordering reruns the full pipeline; runs are therefore expected to span many sessions via
  checkpoints, and single-order mode is available when quota is limited; small subsets are
  used for smoke tests and development.
- Datasets and corpora are obtained from their public sources. PubMed/PMC content is obtained
  only through the paper's online services, in a session with internet enabled, and persisted for
  offline reuse; no local PubMed index is built. Licensed corpora and model weights
  are downloaded locally and not committed.
- Model access is local inference; no paid external API is required.
- The model, embedding, reranker, NER, and corpus choices are fixed by the reference document and
  constitution; they are experimental parameters, not open design decisions. Generative 7–8B
  models run 4-bit quantized on Kaggle (a recorded deviation); absolute accuracies may therefore
  differ from the paper's, while comparisons between arms remain controlled.
- The auxiliary evaluations in the paper (LLM-as-a-judge, entity masking, extra biomedical models
  Meditron3, Med42, MMed-Llama) are out of scope, but the model registry must allow them to be
  added later.
- Results are viewed as files (tables and records); no graphical interface is required.
- The team has four members, each running their own work plan on their own Kaggle account; there
  is no live coordination between accounts (no shared database). Sharing happens only through
  Kaggle datasets (the prepared corpus/indexes from one member; outputs for merging). Within one
  account, one plan runs at a time.
