# CLAIMS on medical QA: experiments in detail

This document describes every experiment of the project: what each one asks, how it was set up and
run, what was measured, how answers were scored, and what is known about the results so far.
Sources: `configs/base.yaml`, `configs/experiments/exp1–4.yaml`, `docs/experiment-scope.md`,
`docs/CLAIMS_models_methods_experiments.md`, the method code in `src/claimsqa/methods/`, and the
merged results in `results/`.

> **Status (2026-12-28).** All four experiments are complete and merged. Accuracy is being
> rescored because the answer-extraction step forced a letter on answers that gave none (section 8).
> Two judges label the affected answers; Claude's labels are complete, Gemini is relabeling with
> the final rules. Numbers marked *forced* are the original scores; final accuracies come from
> `results/rescored/` once both label sets are in.

---

## 1. Overview

| | Exp 1: overall | Exp 2: QA model | Exp 3: corpus | Exp 4: roots and latency |
|---|---|---|---|---|
| Question | Does CLAIMS beat standard baselines, and what does the simplification (P vs P0) cost? | Does the effect hold with a medical answering model? | Does adding PubMed to the textbooks help? | How fast are P0 and P, and how much does the number of roots k matter? |
| Methods | B0, B1, B2, P0, P | P0, P | P0, P | P0, P |
| Varied factor | method | answering model: Mistral-7B-Instruct v0.1 vs BioMistral-7B | corpus: T (textbooks) vs TP (textbooks + PubMed) | number of roots k: 5 vs 10 |
| Datasets | MedQA-US, PubMedQA\*, MMLU-Med | MMLU-Med | MMLU-Med | MMLU-Med |
| Questions | 300 per dataset (900) | 300 | 300 | 100 (the first 100 of the 300) |
| Answers recorded | 4,500 | 1,200 | 1,200 | 400 |
| Run mode | 3 questions at a time | 3 at a time | 3 at a time | **one at a time, strict latency** |
| Latency reported? | no (not comparable) | no | no | **yes** |
| Config | `configs/experiments/exp1.yaml` | `exp2.yaml` | `exp3.yaml` | `exp4.yaml` |
| Run id | `exp1_overall-94c4c2c6` | `exp2_models-10db6969` | `exp3_corpus-4bdea583` | `exp4_roots-34e8aabe` |

Everything not listed as varied is held fixed within an experiment: question set, retrieval output,
pipeline LLM, prompts, decoding, answer extraction and scoring.

---

## 2. Shared setup

### 2.1 Datasets (MIRAGE benchmark release)

| Dataset | Full set | Format | Used |
|---|---|---|---|
| **MedQA-US** | 1,273 USMLE-style questions | 4 options (A–D), clinical vignettes | 300 |
| **PubMedQA\*** | 500 research questions (without the gold abstract) | 3 options: A = yes, B = no, C = maybe | 300 |
| **MMLU-Med** | 1,089 questions from 6 subjects (anatomy, clinical knowledge, professional medicine, medical genetics, college medicine, college biology) | 4 options (A–D) | 300 |

**Sampling** (`configs/base.yaml → sample`, seed 2026, identical for every method and member):

- MedQA and MMLU: the first 300 of the stratified 500-question samples written by `prepare-data`.
  The samples are stored interleaved, so the first 300 are stratified too (MedQA by USMLE step,
  MMLU by subject).
- PubMedQA\*: a seeded random 300 of its 500 questions.
- Exp 4: the first 100 of the 300 MMLU questions (`sample.take: {mmlu: 100}`).
- Every run's manifest records its question list and its hash; the answer key file used by the runs
  has sha256 `6f7f08c6…`, recorded in all four manifests.

**Answer ordering:** one ordering, the original option order (`orderings: 1`). The paper averages
over 5 shuffled orderings; this was dropped for compute (each ordering repeats the whole pipeline).

**Constant-letter baselines on the sampled questions** (from the answer key):

| Dataset | Share of correct letters | Best constant answer | Its accuracy |
|---|---|---|---|
| MedQA | A .303, B .253, C .257, D .180 | always A | 0.303 |
| PubMedQA | yes .583, no .320, maybe .097 | always "yes" | **0.583** |
| MMLU | A .193, B .257, C .230, D .320 | always D | 0.320 |

### 2.2 Retrieval corpus

Corpus level **TP** = MedQA medical textbooks + PubMed/PMC (Exp 3 also uses **T** = textbooks only).
Simple Wikipedia and StatPearls are built (their hashes appear in the manifests) but not used.

| Source | Content | Retrieval | Per question |
|---|---|---|---|
| Textbooks | 18 English MedQA textbooks, 25,797 chunks (SentenceSplitter 1,000 tokens, overlap 200) | BM25 and bge-large dense, each top 20, fused with reciprocal-rank fusion (RRF, k = 60) | top 3 chunks |
| PubMed / PMC | GLKB semantic search → top 3 articles; PMC full text (BioC, semantic chunking at the 95th-percentile breakpoint) when available, otherwise the abstract | the 3 articles' chunks pooled, ranked with BM25 + dense, RRF | top 6 chunks |

All text is finally split to ≤ 1,024 tokens. **TP gives 9 chunks per question, T gives 3.** PubMed
searches were prefetched once for every sampled question during data preparation, so runs are
reproducible and do not depend on the network.

**Query preparation** (shared by every method with retrieval): the question is rewritten into a
search query (`rewrite_question.txt`) and a HyDE candidate answer with explanation is generated
(`hyde.txt`). The retrieval query combines the rewritten question, the options and the HyDE
explanation. All methods of a question see **the same retrieved chunks**; a shared-retrieval check
in every report verifies this (passed in all four experiments).

### 2.3 Models

| Role | Model | Precision / backend | GPU |
|---|---|---|---|
| Pipeline LLM (rewrite, HyDE, claims, triples, summaries) and default answering model | Mistral-7B-Instruct v0.1 (`casperhansen/mistral-7b-instruct-v0.1-awq`) | 4-bit AWQ, vLLM, 8,192-token context | T4 #0 |
| Second answering model (Exp 2 only) | BioMistral-7B (`BioMistral/BioMistral-7B-AWQ-QGS128-W4-GEMM`) | 4-bit AWQ, vLLM | T4 #0 |
| Embedder (dense retrieval, entity clustering, compression clusters) | `BAAI/bge-large-en-v1.5` | fp16 | T4 #1 |
| Reranker (claim and chunk relevance, P0's root reranking) | `BAAI/bge-reranker-v2-gemma` | fp16 | T4 #1 |
| NER fallback for triples | SciSpaCy `en_core_sci_scibert` 0.5.4 | fp32 | T4 #1 |

Exact model revisions are recorded in each manifest. Decoding is greedy (temperature 0) everywhere.
Token limits per call: rewrite 256, HyDE 512, claims 1,024, triple 128, summary 512, QA 512,
answer extraction 16. QA context is capped at 6,000 tokens.

**Hardware:** Kaggle, 2 × NVIDIA T4 (16 GB each); the run refuses other accelerators.

### 2.4 Answering and answer extraction (all methods)

1. **QA call.** The answering model receives the method's context, the question and the options:
   ```
   Contexts: {context}
   Question: {question}
   Answer Options: A. … B. … C. … D. …
   ```
   B0 uses the same prompt without the `Contexts:` line.
2. **Extraction call.** The same model reads the QA output and returns the final option as JSON,
   `{"answer": "b"}`. Decoding is constrained by a JSON schema that only allows the option letters
   (the paper uses lm-format-enforcer for the same purpose).
3. **Scoring.** The letter is mapped to its option text and compared with the answer key's text
   (exact match). Scoring runs only on saved records; the pipeline never sees the answer key.

Section 8 explains why step 2 needed a correction.

---

## 3. Methods

| ID | Name | Context given to the answering model |
|---|---|---|
| **B0** | No retrieval | none (parametric knowledge only) |
| **B1** | Flat RAG | the 9 retrieved chunks reranked against the question; the top 5 concatenated as `[i] (source: title) text` (whole chunks, dropped from the bottom if over 6,000 tokens) |
| **B2** | Claim RAG | claims extracted from the chunks (same claims as P0/P), duplicates removed, top 30 by relevance as a bullet list. No graph |
| **P0** | Original CLAIMS | full pipeline below, faithful to the paper |
| **P** | Simplified CLAIMS | same pipeline with two simplifications |

### 3.1 The CLAIMS pipeline (P0 and P)

| Stage | What happens | P0 | P |
|---|---|---|---|
| Claim extraction | Each chunk → atomic, decontextualized claims (`CLAIM:` lines), then a verification pass that adds missing claims (`NO_ADDITIONAL_CLAIMS` if none); duplicates removed | shared | shared |
| Relevance | Each claim scored against the question with the reranker | shared | shared |
| Triple extraction | One (subject, predicate, object) per claim; fallbacks: triple repair → entity pair + relation → SciSpaCy entities with relation "associated" | shared | shared |
| Entity matching | Merge surface forms of the same entity | **embeddings + UPGMA (average linkage) at cosine 0.8; numeric entities kept apart** | **exact match after normalization (lowercase + simple rules)** |
| Graph | Undirected multigraph: entities are nodes, claims are edges (parallel edges allowed) | same | same |
| Root selection | Choose k "claims of interest" | **top 10 by relevance → one-hop test summary for each → rerank the summaries → drop roots that are one-hop neighbours of higher-ranked roots → keep up to k** | **top k by relevance, used directly** |
| Layerwise summarization | Per root: claims grouped by distance from the root; summarized from the outermost layer inward, each claim merged with the summaries one layer further out; outermost claims keep their text | same | same |
| Compression | If root summaries exceed 2,000 tokens: K-Means clusters (~1,000 tokens each) summarized, up to 5 rounds | same | same |
| Attribution | Documents on the root paths reranked against the final context (document-level) | same | same |
| QA + extraction | Section 2.4 | same | same |

P differs from P0 **only** in entity matching and root selection. Work that does not depend on
those (claims, relevance, triples) is computed once per question and shared by B2, P0 and P, so
their comparison is not affected by different extraction noise.

---

## 4. Experiment 1: overall comparison (`exp1_overall`)

**Question.** Does structuring retrieved evidence as claims (B2) and as a summarized claim graph (P0,
P) help a 7B model answer medical questions, compared with no retrieval (B0) and plain RAG (B1)?
And does the simplified P lose accuracy against the faithful P0?

**Design.**
- Methods: B0, B1 (top 5 chunks), B2 (top 30 claims), P0 (k = 10), P (k = 10).
- Datasets: MedQA, PubMedQA\*, MMLU-Med, 300 questions each, corpus TP, answering model Mistral-7B.
- 900 questions × 5 methods = 4,500 answers.

**Execution.** Run on Kaggle, 3 questions at a time with their LLM calls merged into shared vLLM
batches (throughput mode). The work was split by dataset:

| Member | Part | Sessions |
|---|---|---|
| member1 | MedQA 0–299 | 5 |
| member2 | PubMedQA 0–299 | 4 |
| member3 | MMLU 100–299 (positions in the sample) | 5 |
| member4 | MMLU 0–99, after Exp 4 (reusing Exp 4's cached work for P0 and P) | 2 |

The merge checked that the four plans cover every question exactly once and that every member used
the same configuration, prompts, corpus and models.

**Outputs** (`results/exp1_overall-94c4c2c6/report/`): `accuracy.csv`, `accuracy_topics.csv`
(MMLU subjects), `winloss_<A>_vs_<B>.csv` for every pair of methods, `p0_vs_p.csv` (paired
accuracy and latency difference per dataset), `latency.csv` (not comparable), `report.json`,
`summary.md`.

**Forced accuracy** (original scoring, before the correction in section 8):

| Method | MedQA | PubMedQA | MMLU |
|---|---|---|---|
| B0 | 0.420 | 0.373 | 0.510 |
| B1 | 0.380 | 0.577 | 0.273 |
| B2 | 0.497 | 0.523 | 0.553 |
| P0 | 0.423 | 0.547 | 0.507 |
| P | 0.430 | 0.613 | 0.520 |

These numbers are distorted for B1, P0 and P (section 8): B1 on PubMedQA mostly reflects forced
"yes" answers, and B1 on MMLU mostly forced "A" answers. Use the rescored table for conclusions.

**Things to report alongside accuracy.**
- The **no-answer rate** per method and dataset (B1 left 287 of 300 PubMedQA answers without a
  letter).
- The always-yes baseline on PubMedQA (0.583).
- Paired tests for P vs P0 and P vs B2 on the same questions (McNemar), and bootstrap confidence
  intervals; with 300 questions, differences below ~5 points are within noise.

---

## 5. Experiment 2: answering model (`exp2_models`)

**Question.** Is the effect of the CLAIMS context specific to Mistral-7B, or does it hold with a
biomedical model of the same size?

**Design.**
- Methods: P0 and P, k = 10, corpus TP, the 300 MMLU questions.
- Varied: the **answering model only**: Mistral-7B-Instruct v0.1 vs BioMistral-7B.
- The context is built **once** with the pipeline LLM (Mistral) and given unchanged to both
  answering models, so any difference comes from the answering step alone.
- 300 × 2 methods × 2 models = 1,200 answers. Qwen3-8B was planned and dropped for compute.

**Execution.** Run by member3 (MMLU 100–299) and member4 (MMLU 0–99) after their Exp 1 part. The
Mistral half is identical to Exp 1 (it came from the cache: same contexts and answers on all 300
questions, verified); only the BioMistral answers were new GPU work.

**Outputs:** `results/exp2_models-10db6969/report/`, with the per-model table under `exp2_models`
in `report.json` (accuracy per model and method, gain of P over P0 per model). `p0_vs_p.csv` is
empty here by design (labels carry the model name).

**Forced accuracy:**

| Answering model | P0 | P |
|---|---|---|
| Mistral-7B-Instruct v0.1 | 0.507 | 0.520 |
| BioMistral-7B | 0.513 | 0.527 |

The two models fail to name a letter differently. Mistral leaves 80–85 of 300 answers without a
letter, but most of those still imply an option (43–52 implied, 32–37 none). BioMistral leaves
53–62 without a letter and almost all of them answer nothing (45–50 none, 5–12 implied). The
forced "A" therefore helps BioMistral relatively more, and after rescoring Mistral is slightly
ahead (Claude's labels: P0 0.537 vs 0.507, P 0.540 vs 0.530).

---

## 6. Experiment 3: corpus (`exp3_corpus`)

**Question.** Does adding PubMed/PMC evidence to the textbooks improve CLAIMS?

**Design.**
- Methods: P0 and P, k = 10, Mistral-7B, the 300 MMLU questions.
- Varied: the **corpus**: T (textbooks only, 3 chunks per question) vs TP (textbooks + PubMed,
  9 chunks).
- 300 × 2 methods × 2 corpora = 1,200 answers.
- Replaces the paper's four corpus levels (Wikipedia → + textbooks → + StatPearls → + PubMed),
  since Wikipedia and StatPearls are not used.

**Execution.** Run by member3 and member4. TP is Exp 1's setting and came from the cache: P is
identical to Exp 1 on all 300 questions; P0 matches on 299 (one question's context was rebuilt with
a slightly different result, so Exp 3 reports P0[TP] = 0.503 against Exp 1's 0.507). Only T was new
work.

**Outputs:** `results/exp3_corpus-4bdea583/report/`, table `by_corpus_level` in `report.json`
(accuracy, mean and median latency per corpus and method).

**Forced accuracy:**

| Corpus | P0 | P |
|---|---|---|
| T (textbooks) | 0.503 | 0.497 |
| TP (textbooks + PubMed) | 0.503 | 0.520 |

---

## 7. Experiment 4: number of roots and latency (`exp4_roots`)

**Question.** How long do P0 and P take per question, where does the time go, and what does
halving the number of roots (k = 10 → 5) change in time and accuracy?

**Design.**
- Methods: P0 and P, Mistral-7B, corpus TP, the first 100 of the 300 MMLU questions.
- Varied: **k = 10 and k = 5** (k = 15 dropped for compute).
- 100 × 2 methods × 2 k = 400 answers.

**Strict latency protocol** (`strict_latency: true`), the only experiment whose times are reported:
1. One question at a time (no batching with other questions).
2. Every model and search index loaded and warmed up before the first question, so no stage
   includes loading.
3. Each method answered separately, so each has its own QA time.
4. Its own cache, which must start empty.
5. Only compute is recorded: time waiting for the GPU or a lock is measured and excluded.
6. Each (k, method) computed from scratch, with its own cache keys.
7. Query preparation (rewrite + HyDE) regenerated so its cost is measured; retrieval still uses the
   prefetched PubMed results.
8. Work shared by P0 and P and by both k (claim extraction, relevance, triples, graph) is computed
   once per question and charged to each method at its measured time.

Not measured: the GLKB network search and the chunking of fetched articles (done once in data
preparation). k = 10 runs first; its work is also stored in the ordinary cache, which member4's
Exp 1–3 runs on these 100 questions reused (Exp 1 = Exp 4 at k = 10 on all 100, verified).

**Execution.** member4, first item of their plan, one question at a time (about 12–20 min per
question).

**Latency results** (seconds per question, n = 100; `report/latency_stages.csv`):

| Method | k | Root selection | Summarization | Context build | **End to end** (mean / median / p90) |
|---|---|---|---|---|---|
| P0 | 10 | 36.0 | 396.1 | 620.1 | **638 / 583 / 1,083** |
| P0 | 5 | 27.7 | 278.0 | 493.6 | **510 / 455 / 805** |
| P | 10 | 0.0 | 71.6 | 259.2 | **278 / 247 / 398** |
| P | 5 | 0.0 | 46.8 | 234.1 | **250 / 232 / 335** |

Shared stages, identical for all four (mean s): query preparation 10.6, retrieval 1.0, claim
extraction 130.9, relevance 5.5, triple extraction 49.8. Graph building: P0 0.28 s (embedding +
UPGMA), P 0.008 s (string matching). QA ≈ 4–6 s, answer extraction ≈ 1 s.

Reading the table:
- **P is about 2.3× faster than P0 at k = 10** (278 s vs 638 s). The saving comes from root
  selection (P0's test summaries, 36 s) and above all from summarization (72 s vs 396 s). The
  cause is the entity matching: P0's embedding clustering merges entities (129 per question vs
  179 for P), which joins the claims into far fewer and larger components (32 per question with
  36.5 claims on average and up to 7.4 layers, against 69 components of 6.9 claims and 3.2 layers
  for P). Every root's component has to be summarized layer by layer, so P0 summarizes much more,
  even though its pruning leaves it only 5.0 roots on average at k = 10 (2.9 at k = 5) against P's
  10 (5).
- **Halving k saves 20% for P0** (638 → 510 s) but only 10% for P (278 → 250 s), because P's time
  is dominated by the shared claim and triple extraction (~180 s).
- Claim extraction alone (131 s) is the largest single cost of every CLAIMS variant, and it is
  shared with B2.

**Accuracy** (forced) was 0.480 for all four settings: a coincidence (the contexts differ in every
question and the answers in 23–27% of them). With 100 questions, accuracy differences of less than
about 9 points cannot be resolved; Exp 4 is about time.

---

## 8. Scoring correction: answers that gave no option

### 8.1 The problem

The answer-extraction step (section 2.4) is constrained to output a valid letter and has no "none"
option. When the free-text answer does not choose an option, the model still has to emit one, and
it emits **"a"** in about 95% of these cases (the extraction prompt's only example is `"a"`, it is
the first listed letter, and decoding is greedy). The code itself never invents a letter: in all
7,300 records the stored letter is exactly the model's extraction output.

Why answers give no option: the QA prompt has no instruction to answer and no `Answer:` cue, so with
a long context Mistral-7B often continues by summarizing the context ("The seventh article
discusses…"). About 83% of these answers end normally; the rest hit the 512-token limit in
repetition loops.

Effect: on PubMedQA "A" means "yes", which is correct for 58% of the sampled questions, so forced
answers **inflate** PubMedQA scores (B1 at 0.577 is the always-yes rate). On MMLU, A is correct
for only 19%, so forced answers **deflate** scores (B1 at 0.273).

### 8.2 Rescoring protocol (`scripts/rescore_answers.py`)

Every answer is classified from its free text (`raw_output`):

| Category | Rule | Scored as |
|---|---|---|
| **letter** | The answer names exactly one option letter: starts with it ("B. no", "Answer: C. maybe"), says "the answer is D", or writes a letter followed by that option's own text ("… is A. Silvery plaques …") | that letter (14 answers where the old extraction read another letter are corrected) |
| **implied** | No single letter; both judges agree the answer implies option X | X |
| **none** | No single letter; both judges agree it implies no option | wrong |
| **disputed** | The judges disagree | wrong in the consensus score; each judge's own score is also reported |

5,050 answers name a letter; 2,250 (1,826 distinct texts) went to the judges.

**Judges.** Two chat assistants (Claude and Gemini) label the 1,826 texts independently, in 25
batches of 75. They see only the question, the options and the answer: never the correct answer or
which method wrote it. They are told to label what the answer commits to, even if it is wrong, and
NONE if it takes no position. Final rules (also in `results/labeling/gemini_rejudge_prompt.txt`):
summaries get a letter only if they state the fact asked for (paraphrases count); for yes/no/maybe,
"cannot be determined" or "unclear" as the conclusion is maybe, while a clear conclusion followed
by a routine "more research is needed" keeps its yes/no; "depends on the patient" is NONE;
unlisted drugs or diagnoses are NONE; if a letter and the text disagree, the text wins only when it
restates another option in full.

**Quality checks done so far.**
- Every stored `correct` value was rechecked against the answer key: 0 of 7,300 differ.
- First-round agreement between the judges: 91.8%, Cohen's κ = 0.884 (MedQA 98%, MMLU 96%,
  PubMedQA 79%). Disagreements are almost all "letter vs NONE".
- Blind spot-check of 32 random items (weighted to PubMedQA and disagreements): Claude matched the
  reference reading on 31/32 counting borderline cases, Gemini on 24/32; Gemini's errors were all
  NONE given to answers that do conclude. This led to the final rules and to Gemini's relabeling.

**Outputs:** `results/rescored/rescored_accuracy.csv` (per experiment, method and dataset: counts
per category, forced, consensus and per-judge accuracy, accuracy on letter answers only),
`baselines.csv`, `rows.jsonl` (one row per answer), `summary.md`.

### 8.3 What changes (Claude's labels; final numbers pending Gemini)

| Exp 1 | MedQA forced → rescored | MMLU forced → rescored | PubMedQA forced → rescored |
|---|---|---|---|
| B0 | 0.420 → 0.417 | 0.510 → 0.503 | 0.373 → 0.377 |
| B1 | 0.380 → 0.343 | 0.273 → 0.343 | 0.577 → 0.480 |
| B2 | 0.497 → 0.477 | 0.553 → 0.557 | 0.523 → 0.520 |
| P0 | 0.423 → 0.437 | 0.507 → 0.537 | 0.547 → 0.467 |
| P | 0.430 → 0.410 | 0.520 → 0.540 | 0.613 → 0.563 |

Robust under both judges so far: no method beats always-yes on PubMedQA; P beats P0 on PubMedQA;
on MMLU, P, P0 and B2 are within about 2 points; B1 is the weakest retrieval method on MedQA and
MMLU; B0 and B2 hardly change because they almost always name a letter.

---

## 9. Deviations from the original CLAIMS paper

1. Corpus: textbooks + PubMed only (no Simple Wikipedia, no StatPearls); Exp 3 compares T vs TP
   instead of four corpus levels.
2. PubMed: the top 6 chunks of the pooled chunks of 3 articles, instead of all chunks.
3. 300 questions per dataset (stratified MedQA and MMLU samples, random PubMedQA\* subset) instead
   of the full sets; Exp 4 on 100.
4. One answer ordering instead of five; no ordering-robustness analysis.
5. 4-bit AWQ quantization of the 7B models (vLLM) on T4 GPUs.
6. Exp 2 without Qwen3-8B; Exp 4 without k = 15.
7. Prompts written for this project where the paper gives none: question rewrite, triple repair,
   entity pair, relation.
8. Outermost-layer claims keep their original text (summarization starts one layer in).
9. Latency is reported only from Exp 4; Exp 1–3 times come from batched runs and are not comparable.
10. Exp 1–3 results for P0 and P on MMLU 0–99 reuse Exp 4's computation (same inputs, same cache).
11. Accuracy is rescored as in section 8 in addition to the paper's forced-choice extraction.

Note for the paper: the deviations list printed in each `summary.md` still mentions Qwen3-8B, and
the corpus line lists StatPearls and Simple Wikipedia (built but not used) without PubMed; correct
both by hand.

---

## 10. Reproducibility and files

| What | Where |
|---|---|
| Experiment settings | `configs/base.yaml`, `configs/experiments/exp1–4.yaml` |
| Team plans (who ran what) | `plans/member1–4.json`, plan id `team4-v4` |
| Prompts | `src/claimsqa/prompts/v1/` |
| Merged results per experiment | `results/<run id>/`: `manifest.json` (config, models with revisions, corpus hashes, question list hash, sessions), `scored.jsonl` (every answer with prompt, raw output, extraction, per-stage times, graph statistics, `correct`), `report/`, `artifacts/` (claims and summaries of 3 example questions) |
| Rescoring | `scripts/rescore_answers.py`, `results/labeling/` (batches, items, judges' labels), `results/rescored/` |
| Answer key | `data/claimsqa_ground_truth/data/datasets/benchmark.json` (private, not committed) |

Statistical precision with 300 questions: ±5.5 points (95% CI) for one method's accuracy around
60%, ±5.1 points for a paired difference; with 100 questions (Exp 4): ±9.6 and ±8.8 points.
