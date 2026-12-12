# Reduced experiment scope (2-week Kaggle budget)

Status: **implemented** (configs, code, plans `team4-v4`, 2026-12-12). Times are measured on
Kaggle T4 x2 (MedQA) where noted, otherwise estimates.

**Decided scope:**

- 1 answer ordering.
- **300 questions per dataset:** MedQA-US, PubMedQA\*, MMLU-Med.
- Corpus: **MedQA textbooks + PubMed** only (level `TP`). Simple Wikipedia and StatPearls are not
  used.
- PubMed reduced to the top 6 pooled chunks of 3 articles.
- Exp 2–4 on MMLU-Med with **P0 and P**, k = 10.
- **Exp 4 is the latency experiment:** 100 MMLU questions, measured one at a time.

## 1. Why the scope must shrink

| | |
|---|---|
| GPU budget | 4 members × ~30 GPU-hours/week × 2 weeks = **~240 GPU-hours** |
| Overheads | data preparation and PubMed prefetch (done), session start-ups, failed sessions |
| Left for the experiment runs | **~190–200 GPU-hours** |
| Original scope | Exp 1 on 2,862 questions + Exp 2–4 on 1,089 MMLU questions, 5 answer orderings each: **~420–1,400 GPU-hours** |

Measured on Kaggle (2026-12-11), one question with all five methods takes ~9.5 min when questions
run one at a time and ~6–8 min when 3 run at once. 500 questions per dataset would need about the
whole budget, so the samples were cut to 300 (sections 5–6).

## 2. Experiments

| Experiment | Original | Decided | Questions | How it runs |
|---|---|---|---|---|
| Exp 1: overall comparison | B0, B1, B2, P0, P at L4 | same methods, corpus **TP**, k = 10 | 300 each of MedQA, PubMedQA, MMLU | 3 questions at a time |
| Exp 2: QA model | B0, P × Mistral-7B, Qwen3-8B, BioMistral-7B | **P0, P × Mistral-7B, BioMistral-7B**, k = 10 | the 300 MMLU | contexts and Mistral answers from Exp 1's cache; only BioMistral answers are new |
| Exp 3: corpus | P at L1–L4 | **P0, P at T (textbooks) and TP (textbooks + PubMed)**, k = 10 | the 300 MMLU | TP from Exp 1's cache; T is computed |
| Exp 4: number of roots k, **latency** | P at k = 5, 10, 15 | **P0, P at k = 5 and 10** | the first 100 of the 300 MMLU | **one question at a time, strict latency** (section 2a) |

Exp 1–3 measure accuracy. Their stage times are recorded but are **not comparable**: several
questions share GPU batches, so a stage's time depends on what ran alongside it. The report labels
them so. Latency findings come only from Exp 4.

### 2a. Exp 4: strict latency measurement

`strict_latency: true` in `configs/experiments/exp4.yaml` makes the run:

1. process **one question at a time** (`--parallel` is ignored);
2. **load and warm up** every model (Mistral, embedder, reranker, NER) and the search indexes
   before the first question, so no stage time includes loading;
3. answer **each method separately**, so each gets its own QA time;
4. use **its own cache** (`runs/cache-exp4_roots`), which must start empty: a marker file names
   the run, and a non-empty cache of anything else is refused;
5. record only compute in each stage: time spent queueing for the GPU or waiting for a shared lock
   is measured and left out (with one question at a time there is practically none);
6. measure each (k, method) from scratch: each has cache keys of its own, so none reuses part of
   another's batched LLM work (which could only be charged an averaged share of that batch);
7. time query preparation (rewrite + HyDE) by generating it again: the prefetched query costs
   nothing to load. Retrieval still uses the prefetched query.

Recorded per method and question: query preparation, retrieval, claim extraction, relevance,
triple extraction, graph, root selection (with P0's test summaries), layer-by-layer summarization,
final compression, attribution, QA, answer extraction, and end-to-end. Work shared by P0 and P
and by both k (claim extraction, relevance, triples, graphs) is the identical computation: it is
done once per question and charged to each method once, at its measured time. Root selection,
summarization, final compression, attribution and QA are computed for each (k, method).
k = 10 runs first; its work is also stored under the ordinary cache keys, so member4's later
Exp 1–3 runs on these questions reuse it.

Not measured: the PubMed search itself (GLKB API, network) and the chunking of the fetched
articles. They were done once in the data preparation for every question; retrieval time covers
ranking the stored PubMed chunks and searching the textbooks.

The report writes `latency_stages.csv` (mean, median, 90th percentile per method, k and stage)
and per-stage tables in `summary.md`.

### 2b. Reuse between experiments

Every LLM call, rerank and root summary is cached by its exact input, so identical work is never
computed twice by the same member:

- **Exp 4 → Exp 1–3 on MMLU 0–99:** member4 runs Exp 4 first. Later runs read Exp 4's cache
  read-only, so P0, P and B2's claims for those questions come from it. The reuse only goes this
  way; nothing flows back into Exp 4.
- **Exp 1 → Exp 2 and 3:** each MMLU question's Exp 1, 2 and 3 stay with one member, so Exp 2's
  Mistral half and Exp 3's TP setting come from Exp 1's cache.
- The caches carry over between sessions through `--resume-from` (the notebook passes the newest attached output; tested).

## 3. PubMed retrieval change

The paper keeps every chunk of the 3 retrieved PubMed articles. PMC full texts give 20–50 chunks
each, so PubMed made up ~75% of all chunks and most of the run time.

New procedure, per question:

1. GLKB semantic search returns the **top 3 articles** (unchanged).
2. Each article is chunked as before: PMC full text (BioC) with semantic chunking, else its abstract.
3. The chunks of the 3 articles are **pooled** and ranked against the query with **BM25** and
   **bge-large dense vectors** (with the bge query instruction), each list's top 20.
4. The two lists are fused with **RRF (k = 60)**, the same as for textbooks and StatPearls.
5. The **top 6 chunks** are kept.

| | Before | After |
|---|---|---|
| Chunks per question | 9 local + ~26 PubMed ≈ 35 | 9 local + 6 PubMed = **15** |
| LLM work per question | 1× | **~0.4×** |
| Extra cost of the ranking | — | ~1 s per question (embedding ~30–150 chunks; repeats cached) |

The prefetch still stores all chunks, so the selection is a setting (`pubmed.articles`,
`pubmed.top_chunks`) that can be changed without fetching again. This is a deviation from the
paper and is reported as one.

## 4. Answer orderings

The paper's protocol averages over 5 orderings of the answer options. Each ordering repeats the
whole pipeline (the options are part of the retrieval query), so 5 orderings cost 5×.

**Decided: 1 ordering**, the original option order, for every experiment. No option shuffling
enters the results. The ordering-robustness analysis is not run and is reported as a limitation.

## 5. Question samples

**Decided: 300 questions per benchmark.** No new data was needed: the prepared data already has
500-question samples and their PubMed results.

| Benchmark | Questions | How |
|---|---|---|
| **MedQA-US** | the first 300 of the stratified 500-question sample | The sample is stratified by USMLE step and stored in interleaved order, so its first 300 are stratified too (`sample.take`). |
| **PubMedQA\*** | a seeded random 300 of the 500 | Computed in memory from the question file (same seed, same 300 for everyone); nothing is written. |
| **MMLU-Med** | the first 300 of the stratified 500-question sample (by subject) | Exp 2 and 3 use the same 300; Exp 4 the first 100 of them. |

Rules:

- One fixed seed (`sample.seed: 2026`); the same lists for every method and member; each run's
  manifest records its question list and its hash.
- Every question in these lists has prefetched PubMed results.

## 6. Cost estimate

Measured per question on Kaggle T4 x2 (MedQA, all five methods): ~9.5 min one at a time, ~6–8 min
with 3 at a time (to be confirmed by the first sessions of the plan).

| Part | Basis | GPU hours |
|---|---|---|
| Exp 1: 900 questions | ~6 min each (3 at a time) | ~90 |
| Exp 2: BioMistral answers for P0 and P, 300 MMLU | answering only | ~2 |
| Exp 3: textbooks only, P0 + P, 300 MMLU | ~40% of a question | ~12 |
| Exp 4: 100 MMLU, one at a time, P0 + P, k = 10 and 5 measured separately | ~12 min each | ~20 |
| Exp 1–3 on MMLU 0–99 after Exp 4 | mostly from Exp 4's cache | ~(saved ~9) |
| Session start-ups | ~20 × ~10 min | ~4 |
| **Total** | | **~115–130** (worse case ~160) |

Against ~190–200 available, the margin is ~60 h (worse case ~35 h), without Colab.

### Team plans (`plans/`, plan id `team4-v4`)

| Member | Work, in run order | GPU hours |
|---|---|---|
| member1 | Exp 1 on MedQA 0–299 | ~30 |
| member2 | Exp 1 on PubMedQA 0–299 | ~30 |
| member3 | Exp 1, then Exp 3, then Exp 2 on MMLU 100–299 | ~29 |
| member4 | **Exp 4 on MMLU 0–99 (first)**, then Exp 1, 3, 2 on MMLU 0–99; team reserve | ~26 |

`plan-split` writes these plans and checks that every (experiment, dataset, question) is assigned
to exactly one member, nothing outside the scope, and that Exp 4 runs before any other item on its
questions. `merge` refuses duplicates and lists missing questions.

## 7. Statistical precision

95% confidence half-widths for accuracy around 60%:

| Questions | One method's accuracy | Difference between two methods on the same questions* |
|---|---|---|
| 100 (Exp 4) | ± 9.6 pts | ± 8.8 pts |
| **300 (decided)** | **± 5.5 pts** | **± 5.1 pts** |
| 500 | ± 4.3 pts | ± 3.9 pts |
| 1,089 (full MMLU) | ± 2.9 pts | ± 2.7 pts |
| 1,273 (full MedQA) | ± 2.7 pts | ± 2.5 pts |

\* Paired comparison, assuming the two methods disagree on ~20% of questions.

With 300 questions per benchmark, gaps of about 5 points or more between methods are clearly
detectable; smaller gaps stay uncertain and should be reported with their confidence intervals.
Exp 4 is about latency; its 100 questions give only a rough accuracy for k = 5 vs 10.

## 8. Deviations from the paper to report

1. PubMed: top 6 chunks from the pooled chunks of 3 articles, instead of all chunks.
2. 1 answer ordering instead of 5; no ordering-robustness analysis.
3. 300 questions per benchmark: stratified samples of MedQA-US and MMLU-Med, a random 300 of
   PubMedQA\*, instead of the full sets.
4. Corpus: MedQA textbooks + PubMed only; Simple Wikipedia and StatPearls not used. Exp 3 becomes
   textbooks only vs textbooks + PubMed instead of the paper's L1–L4.
5. Exp 2–4 compare P0 and P (k = 10 in Exp 2 and 3). Exp 2 without Qwen3-8B; Exp 4 without
   k = 15.
6. Exp 4 is the latency experiment: 100 MMLU questions, measured one at a time. Latency from
   Exp 1–3 is not reported as a finding (several questions shared GPU batches).
7. Exp 1–3 results on MMLU 0–99 for P0 and P come from Exp 4's computation (same inputs, same
   cache); see `docs/caveat.md` (to be written).

## 9. Open items

1. **Time per question at 3 at a time**: check `avg …/unit` in the first sessions of each member
   against section 6.
2. **MedQA step labels**: need the original MedQA US test file; otherwise the MedQA sample is
   random (with a warning).
3. `docs/caveat.md`: what reusing Exp 4's work in Exp 1–3 means, and why parallel-run times are
   not latency.

## 10. Implementation

1. PubMed: `pubmed.articles: 3`, `pubmed.top_chunks: 6` (configs/base.yaml). `top_chunks: null`
   restores the paper's procedure.
2. Corpus level `TP` by default; Exp 3 `[T, TP]`.
3. `orderings: 1`.
4. Samples: `sample.sizes` (500 MedQA/MMLU from the prepared files, 300 PubMedQA) and
   `sample.take` (first 300) in configs/base.yaml; Exp 4 `take: {mmlu: 100}`.
5. Experiments: Exp 2–4 arms P0 and P; Exp 4 `strict_latency: true` (section 2a).
6. Parallel questions for Exp 1–3 (`--parallel`, default 3 on GPU): concurrent LLM calls are
   merged into one vLLM batch; queue and lock waits are measured and left out of stage times.
7. Plans `team4-v4` (`plan-split`, checked partition); each run logs its plan at start.
8. Report: per-stage latency for Exp 4 (`latency_stages.csv`); other runs' latency marked not
   comparable.
