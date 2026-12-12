# CLAIMS: Model Stack, Method Variants, and Experimental Plan

> **Note:** this is the original plan (paper scope). The scope actually run - 300 questions per
> dataset, textbooks + PubMed, Exp 2-4 with P0 and P, Exp 4 as the latency experiment - is in
> [experiment-scope.md](experiment-scope.md); where they differ, that file applies.

## Scope and source conventions

This note consolidates the model and experiment information from the uploaded presentation and expands the original CLAIMS implementation using the cited ACL 2026 paper.

- **Presentation source:** *NLP Slide (1).pdf*, especially slides 9–18 (PDF pages 9–18): datasets and retrieval corpora, data protocol, CLAIMS architecture, extraction, graph construction, summarization, baselines, and experiment design.
- **Original method source:** Guan, Huang, and Liu, *Biomedical Question Answering via Multi-Level Summarization on a Local Knowledge Graph*, ACL 2026, §§3–4 and Appendices A, E, G, and J. [ACL Anthology page](https://aclanthology.org/2026.acl-long.743/) · [Full paper PDF](https://aclanthology.org/2026.acl-long.743.pdf).
- **Naming used here:** `P_0` is the faithful original-CLAIMS implementation; `P` is the simplified implementation proposed in the presentation.
- Details taken from the original paper are distinguished from planned choices in the presentation. Where the presentation is internally ambiguous, the ambiguity is called out rather than silently resolved.

---

## 1. Model and software stack

### 1.1 Core models

| Component | Model / software | Role | How it is used |
|---|---|---|---|
| Main LLM | **Mistral-7B-Instruct-v0.1** | Claim extraction, triple extraction, graph summarization, and the main QA model | The original paper uses it for graph construction and summarization across evaluations, without sampling. The main QA experiments use greedy decoding. The presentation also fixes Mistral-7B-Instruct as the base model in Experiments 1, 3, and 4. |
| Dense embedding model | **bge-large-en-v1.5** | Dense retrieval, entity/claim embeddings, and semantic clustering operations | Listed as the base embedding model in the presentation and as the embedding model in the paper. |
| Cross-encoder reranker | **bge-reranker-v2-gemma** | Relevance scoring and reranking | Used to score claims/graph edges against the question and to rerank candidate roots in the original method. It is also listed as the shared reranker in the presentation. |
| Biomedical NER model | **SciSpaCy `en_core_sci_scibert`** | Biomedical/scientific entity recognition | Used as the neural entity-recognition pipeline and as a fallback for malformed triple extraction. In the fallback, it extracts two entities and the relation is set to `associated`. |
| Retrieval framework | **LlamaIndex** | BM25 retrieval, vector retrieval, and sentence splitting | The paper uses its BM25 Retriever, Vector Index Retriever, and SentenceSplitter implementations. |
| Output-constrained decoding | **lm-format-enforcer** | Enforce the answer-extraction JSON format | Used with the answer-extraction prompt so the selected option can be parsed consistently. |

### 1.2 Additional models used in the original paper's auxiliary evaluations

These models are not replacements for the main CLAIMS pipeline LLM; they are used in separate evaluations.

| Model | Purpose |
|---|---|
| **Mixtral-8x7B-Instruct-v0.1** | LLM-as-a-judge evaluations. |
| **BioMistral-7B** | Biomedical-model augmentation evaluation. |
| **Meditron3-8B** | Biomedical-model augmentation evaluation. |
| **Llama3-Med42-8B** | Biomedical-model augmentation evaluation. |
| **MMed-Llama-3-8B** | Biomedical-model augmentation evaluation. |
| **Llama-3.3-70B-Instruct** | Entity-masking evaluation: identify and categorize biomedical entities and their mentions before masking them consistently in the question, options, and retrieved documents. |

The paper reports the model licenses as follows: Mistral/Mixtral and BioMistral use Apache 2.0; Meditron3 uses the Llama 3.1 license; Med42 and MMed use the Llama 3 license; Llama-3.3-70B-Instruct uses the Llama 3.3 Community License Agreement. Check the model cards and license terms again before redistribution or deployment.

### 1.3 Models planned in the presentation's architecture experiment

The presentation proposes the following model variation for **Experiment 2**:

| Category | Model |
|---|---|
| General-purpose | Mistral-7B-Instruct |
| General-purpose | Qwen3-8B |
| Biomedical-domain-specific | BioMistral-7B |

This is the presentation's planned comparison. It is narrower and not identical to the original paper's auxiliary model-augmentation evaluation, which also includes Meditron3-8B, Llama3-Med42-8B, and MMed-Llama-3-8B.

---

## 2. Evaluation datasets

The presentation gives the following dataset sizes and formats. The counts agree with the original paper's dataset-size table when the six MMLU topics are summed.

| Dataset | Number of questions | Task / format | Planned use in the presentation |
|---|---:|---|---|
| **PubMedQA** | **500** | Biomedical research questions; answer classes are Yes / No / Maybe | Experiment 1 and the main evaluation. |
| **MedQA** | **1,273** | Medical-exam questions; multiple choice | Experiment 1 and the main evaluation. |
| **MMLU Clinical Topics** | **1,089** | Six medical/biomedical subjects; multiple choice | Experiment 1 and Experiments 2–4. |

### 2.1 MMLU Clinical Topics breakdown

The original paper provides the per-topic counts:

| MMLU topic | Number of questions |
|---|---:|
| Anatomy | 135 |
| College Biology | 144 |
| Professional Medicine | 272 |
| Clinical Knowledge | 265 |
| College Medicine | 173 |
| Medical Genetics | 100 |
| **Total** | **1,089** |

The paper also uses a separate **MMLU Validation** set of **123** questions for validation and component/hyperparameter analyses. It should not be added to the 1,089-question test total.

### 2.2 Evaluation protocol and controls

The presentation specifies:

- Fixed evaluation samples across compared methods.
- The same retrieval corpus when comparing methods in the same experiment.
- No use of gold answers during retrieval or context construction.
- Reproducible data splits.
- Use the full datasets or predefined subsets when computational resources require it.

The original paper adds that its main QA results use greedy decoding and average results over **five answer-order runs**: one unshuffled run and four shuffled-option runs, intended to reduce multiple-choice positional bias. Its component-level analyses use Mistral-7B-Instruct-v0.1 with greedy decoding once.

For a controlled reproduction, keep the dataset subset, question IDs, option-order schedule, retrieval index, generation settings, answer parser, and token budgets identical across `P_0` and `P`.

---

## 3. Retrieval corpora and retrieval configuration

### 3.1 Corpora

| Corpus | Purpose / content |
|---|---|
| **Simple Wikipedia** | Accessible general explanations of basic scientific concepts; supports broad coverage and cross-document entity linking. |
| **Medical textbooks** | Foundational and structured medical knowledge, standardized terminology, and established medical principles. The presentation identifies the MedQA medical-textbook collection. |
| **StatPearls** | Clinically oriented reference material that connects academic knowledge with practical clinical information. |
| **PubMed / PubMed Central (PMC)** | PubMed abstracts and available PMC full-text articles; supplies research findings and evidence-based clinical information. The paper obtains abstracts from GLKB and retrieves corresponding PMC full text when available. |

### 3.2 Progressive corpus levels for Experiment 3

The presentation varies corpus size while keeping the pipeline, base LLM, and root count fixed:

| Level | Included retrieval sources |
|---|---|
| **Level 1** | Simple Wikipedia |
| **Level 2** | Simple Wikipedia + medical textbooks |
| **Level 3** | Level 2 + StatPearls |
| **Level 4** | Level 3 + PubMed abstracts / PMC full text (complete corpus) |

### 3.3 Original-paper retrieval and chunking details for `P_0`

The original paper describes the following retrieval implementation:

1. **Question preparation:** preprocess the biomedical question using question rewriting and HyDE candidate-answer generation. For a multiple-choice question, HyDE asks the LLM to choose an answer and explain the decision. The final retrieval query combines the rewritten question, answer options, and candidate-answer explanation.
2. **Simple Wikipedia:** use BM25 retrieval.
3. **Medical textbooks and StatPearls:** use both BM25 and dense-vector retrieval, then combine the ranked results with Reciprocal Rank Fusion (RRF).
4. **PubMed abstracts:** retrieve through dense-vector search via the GLKB API. For retrieved abstracts, use the PubMed identifier to check whether the article is in PMC; if so, obtain its full text through the BioC API and chunk it.
5. **Retrieval volume:** retrieve three documents from each retrieval source, as reported in Appendix A.1.
6. **Wikipedia and textbooks chunking:** use LlamaIndex SentenceSplitter with **1,000-token chunks** and **200-token overlap**.
7. **PMC full-text chunking:** use sentence-by-sentence semantic chunking with a **0.95 breakpoint threshold**.
8. **StatPearls chunking:** use the hierarchical chunking scripts from the MedRAG toolkit.
9. **Final input normalization:** further split all input text to at most **1,024 tokens** using LlamaIndex SentenceSplitter and remove special characters before downstream processing.

The original paper does not provide a single universal retrieval `top_k` for every corpus in the presentation's proposed experiment. The explicitly reported value is three retrieved documents per retrieval source; retain the same retrieval outputs across `P_0` and `P` for fair comparisons.

---

## 4. Method `P_0`: faithful original CLAIMS implementation

`P_0` is intended to preserve the original CLAIMS method rather than the presentation's simplifications. Its central idea is to convert retrieved text into decontextualized propositions, connect those propositions through shared entities in a question-local graph, and summarize the connected evidence from the outside of each root neighborhood inward.

### 4.1 Question rewriting and HyDE retrieval

For each question:

1. Rewrite the question into a retrieval-oriented query.
2. Generate a HyDE candidate answer. For multiple-choice QA, the prompt requests both a selected option and an explanation for that selection.
3. Build the final search query using the rewritten question, the answer options, and the candidate-answer explanation.
4. Retrieve from the four corpus groups described in Section 3 using the original retrieval methods and chunking settings.

### 4.2 Claim extraction

The LLM converts each retrieved chunk into a set of propositional claims. Each claim must be:

- **Atomic:** one independently meaningful statement, not several findings bundled together.
- **Decontextualized:** understandable without relying on pronouns, unresolved references, the source paragraph, or another claim.
- **Self-contained:** preserve relevant entities and background, study type/time period, population/sample size, setting, conditions, and statistical significance when present.
- **Faithful:** retain important findings and qualifying details; avoid vague phrases such as “the study found” or “results showed.”

The paper uses a **two-pass / two-gleaning** procedure:

1. **First pass:** extract all claims from the chunk and format each as a separate `CLAIM:` line.
2. **Verification pass:** provide the existing claims and original text; request only additional missing claims. Existing claims must not be rewritten. If no additional information is found, return `NO_ADDITIONAL_CLAIMS`.
3. **Within-document deduplication:** deduplicate the extracted claims so repeated claims do not enter the graph multiple times.

### 4.3 RDF triple extraction

For each atomic claim, extract exactly one RDF-style triple:

`(subject, predicate, object)`

The triple represents the claim's single most important relationship. Each field must contain content supported by the claim.

The original implementation uses sequential fallbacks when the triple output is malformed or a field is empty:

1. **Triple-repair fallback:** send the faulty output back to the LLM, identify the missing or malformed field, and ask it to return a correctly formatted triple.
2. **Entity-and-relation fallback:** separately extract two key entities, then extract the relation between them. If more than two entities are returned, use the first two listed entities.
3. **SciSpaCy fallback:** use SciSpaCy to extract two entities from the claim and assign the relation `associated`.

### 4.4 Entity deduplication

The original method merges alternative surface forms that refer to the same entity:

- Embed entity strings.
- Apply **Unweighted Pair Group Method with Arithmetic Mean (UPGMA)** / unweighted average-linkage clustering.
- Use a cosine-similarity threshold of **0.8** for grouping entities into the same cluster.
- Treat the resulting cluster representative as the canonical graph entity.

The paper includes two further implementation details:

- If **more than half of an entity string's characters are numeric**, treat it as a numeric entity and do not merge it into other clusters. This prevents unrelated numerical nodes from collapsing together due to high embedding similarity.
- Do **not** use character-based Levenshtein distance for biomedical entity matching. Small spelling differences can distinguish medically different entities.

### 4.5 Local graph construction

Build a question-specific undirected multigraph:

- **Node:** a deduplicated entity appearing in an RDF triple.
- **Edge:** the representative claim from which the subject and object entities were extracted.
- **Edge attributes:** at minimum, the original claim and its relevance score to the input question.
- **Edge direction:** treat edges as undirected during subsequent graph processing.
- **Parallel edges:** allow multiple claim edges between the same pair of entity nodes.

The relevance score is computed using the cross-encoder reranker. This score supports the initial ranking of claims and subsequent root selection.

### 4.6 Claims of interest (root) selection

The original method does more than simply choose the top-k claims:

1. Rank graph claims by their relevance scores.
2. Take the **top 10** claims as initial candidates for claims of interest.
3. For each candidate, collect its **one-hop neighboring claims** and concatenate them as local context.
4. Generate a preliminary **test summary** centered on the candidate claim. The prompt asks how the main claim relates to the question while considering its local community.
5. Score/rerank these candidate summaries with the reranker; use the resulting scores to reorder the candidate roots.
6. Apply redundancy pruning: remove claims that are one-hop neighbors of a higher-ranked selected root. This reduces overlapping root neighborhoods while retaining diverse entry points into the graph.

The default configuration is **10 initial claims of interest**. The paper's sensitivity analysis also tests 5 and 15 claims.

### 4.7 Layerwise graph summarization

For each retained root independently:

1. Extract the root's connected component.
2. Partition claims into layers by shortest-path distance from the root: layer 1 is one hop away, layer 2 is two hops away, and so on.
3. Start summarization at the **outermost layer** and move inward toward the root.
4. When summarizing a claim, combine its original claim with summaries already produced for connected claims one layer farther from the root.
5. Process each claim only once per root, using already-computed outer-layer summaries. This prevents cyclic reprocessing.
6. The final root summary therefore captures evidence from its connected component while emphasizing paths and relations around that root.
7. Concatenate the root summaries in their relevance-ranked order.

The layerwise summary prompt instructs the model to preserve important information, integrate related claims, make implicit relationships explicit when supported, remove redundancy/tangential material, and avoid speculation. It emphasizes retaining information that may be needed to connect documents even when that information is not independently central to the question.

### 4.8 Context compression

To keep the combined context within the model's token budget:

- When connected summaries exceed **2,000 tokens**, embed the summaries and cluster them using **K-Means**.
- Estimate a suitable number of clusters from the total input length.
- Summarize each cluster.
- If the resulting summaries still exceed the limit, repeat the clustering-and-summarization process recursively.
- Return the compressed summaries to the layerwise procedure.

The paper identifies the 2,000-token threshold as the setting used in its tests. The exact heuristic for estimating the number of clusters is not specified in the paper.

### 4.9 Final QA and answer extraction

The final QA prompt contains:

```text
Contexts: {context_claims}
Question: {question}
Answer Options: {answer_choices}
```

The concatenated root summaries are passed with the original question and answer options to Mistral-7B-Instruct-v0.1. The main experiments use greedy decoding / no sampling.

For evaluation, the output is standardized into a JSON object containing the selected answer option. The paper reports using Mistral-7B-Instruct-v0.1 for answer extraction and `lm-format-enforcer` to enforce the required JSON format.

### 4.10 Source attribution

The original paper additionally describes document-level source attribution:

1. After generating the final summary, collect documents that appear along relevant connected paths in the graph.
2. Rerank those documents by relevance to the generated summary.
3. Return a prioritized document list for verification.

This is **document-level**, not sentence-level, attribution. The paper notes that layerwise aggregation makes exact source-sentence tracing difficult.

### 4.11 Suggested provenance fields for implementation

The presentation explicitly proposes storing the following fields. They are useful for both `P_0` and `P`, but should be treated as the project's implementation schema rather than as fields fully specified by the original paper:

- `claim_id`
- `original_claim`
- `triple` (`subject`, `predicate`, `object`)
- `source_document_id`
- `retrieved_chunk_id` and/or source span / offsets
- extraction-confidence or validation flags, when available

Preserve source identifiers through claim extraction, graph edges, root summaries, and final answer metadata so that evidence can be inspected later.

---

## 5. Method `P`: simplified CLAIMS implementation

`P` follows the same high-level pipeline as `P_0`, but simplifies entity matching and root selection to reduce implementation and query-time overhead.

### 5.1 Intended pipeline

For a controlled comparison, keep the following components the same as `P_0` unless a separate ablation explicitly changes them:

- Question rewriting and retrieval query construction.
- Retrieval corpora and retrieval outputs.
- Atomic/decontextualized claim extraction.
- RDF triple extraction and structured claim storage.
- A local entity–claim graph / multigraph.
- Outward-to-inward layerwise summarization.
- Context compression and final QA prompt.
- Main LLM, embeddings, reranker configuration, answer parsing, and evaluation controls.

### 5.2 Simplifications

| Component | `P_0`: original CLAIMS | `P`: simplified CLAIMS |
|---|---|---|
| Entity deduplication | Entity embeddings + UPGMA / unweighted average linkage, threshold 0.8; special handling for numeric entities | Normalized exact string matching (lowercasing/case normalization) and basic heuristic rules, as stated on presentation slide 15 |
| Initial root candidates | Top 10 relevance-ranked claims | Direct top-k selection by claim relevance |
| Candidate-root test summary | Generate a one-hop-neighborhood test summary for each initial candidate | Skip |
| Secondary root reranking | Rerank test summaries / candidate roots | Skip |
| Redundancy pruning | Remove one-hop neighbors of higher-ranked roots | Skip unless added as a separate option |
| Layerwise summarization | Outermost-to-innermost, per root | Retained |
| Context compression | K-Means compression when connected summaries exceed 2,000 tokens | Retained for a controlled comparison |

### 5.3 Ambiguities to resolve before coding `P`

The presentation contains two descriptions of entity matching:

- Slide 15 explicitly describes exact string matching, case normalization/lowercasing, and basic heuristic rules.
- Slide 13 also mentions an “embedding threshold” in its proposed simplification note.

This document treats **normalized exact matching plus heuristics** as the default definition of `P`, because it is the more explicit implementation list on slide 15. If an embedding threshold is intended to remain in `P`, specify its model, threshold, and interaction with exact matching before implementation.

The phrase “no reranking” on slide 13 is interpreted here as removing the **secondary reranking of root candidates based on preliminary neighborhood test summaries**. The presentation still lists a shared reranker in the implementation stack. For a fair comparison, retain claim-level relevance scoring for the direct top-k selection in `P`, unless the intended experiment is specifically to remove all reranking.

---

## 6. Baselines and method comparison

The following methods are included in the presentation's baseline plan, excluding the omitted baseline line:

| ID | Method | Definition |
|---|---|---|
| **B0** | No retrieval | The LLM receives only the question and answer options and relies on parametric knowledge. |
| **B1** | Flat RAG | Retrieve raw text passages, rerank if configured, and place the passages directly in the LLM context. |
| **B2** | Reranked claim-only RAG | Extract and rerank propositional claims, but do not build or summarize a graph. This is the claim-only version without graph processing. |
| **P_0** | Original CLAIMS | Full retrieval, claim/triple extraction, embedding-based entity deduplication, graph construction, full root selection/reranking/pruning, layerwise summarization, compression, and QA. |
| **P** | Simplified CLAIMS | Same broad pipeline, but with simplified entity matching and direct top-k root selection. |

**Recommended use of `P_0`:** add it as a separate method arm in Experiment 1. This directly measures the effect of the presentation's simplifications by comparing `P_0` against `P` under identical model, retrieval, dataset, root-count, and decoding settings.

---

## 7. Experimental design

### Experiment 1 — Overall biomedical QA performance

**Research question:** Does the CLAIMS pipeline outperform the baseline approaches in biomedical QA, and what is the effect of simplifying the original implementation?

| Setting | Configuration |
|---|---|
| Fixed base LLM | Mistral-7B-Instruct-v0.1 |
| Retrieval corpus | Full corpus: Wikipedia + medical textbooks + StatPearls + PubMed/PMC |
| Root count | `k = 10` |
| Compared methods | B0, B1, B2, **P_0**, **P** |
| Evaluation datasets | PubMedQA, MedQA, MMLU Clinical Topics |

The presentation originally lists B0, B1, B2, and P. Add `P_0` as a new arm so the original method and simplified method are compared directly. Keep all other settings fixed.

### Experiment 2 — Generalizability across LLM architectures

**Research question:** Does the CLAIMS context improve performance across different LLM architectures, and which models benefit most?

| Setting | Configuration |
|---|---|
| Fixed pipeline | `P` (as in the presentation's planned experiment) |
| Retrieval corpus | Full corpus |
| Root count | `k = 10` |
| General-purpose models | Mistral-7B-Instruct, Qwen3-8B |
| Biomedical model | BioMistral-7B |
| Evaluation dataset | MMLU Clinical Topics, according to the presentation's allocation table |

Compare each model's parametric-only answer with its answer augmented by the context generated by `P`. The original paper's separate biomedical-model augmentation study also evaluated Meditron3-8B, Llama3-Med42-8B, and MMed-Llama-3-8B.

### Experiment 3 — Retrieval corpus scale

**Research question:** How does expanding the retrieval corpus affect QA accuracy, and does additional evidence improve performance or introduce noise?

| Setting | Configuration |
|---|---|
| Fixed pipeline | `P` |
| Fixed base LLM | Mistral-7B-Instruct-v0.1 |
| Fixed root count | `k = 10` |
| Varied factor | Corpus level 1–4 from Section 3.2 |
| Evaluation dataset | MMLU Clinical Topics, according to the presentation's allocation table |

Run the same questions at every corpus level. This isolates the effect of adding textbooks, StatPearls, and PubMed/PMC sources.

### Experiment 4 — Number of root claims

**Research question:** How does the number of selected root claims affect QA accuracy and runtime latency?

| Setting | Configuration |
|---|---|
| Fixed pipeline | `P` |
| Fixed base LLM | Mistral-7B-Instruct-v0.1 |
| Retrieval corpus | Full corpus |
| Varied root count | `k ∈ {5, 10, 15}` |
| Evaluation dataset | MMLU Clinical Topics, according to the presentation's allocation table |

Measure both accuracy and latency. More roots may cover more evidence but also increase graph summarization and context-construction cost.

### 7.1 Shared experimental controls

- Greedy decoding and a fixed random seed for reproducibility, as stated in the presentation.
- Fixed retrieval, embedding, and reranker models across method variants.
- Same evaluation question IDs, corpus snapshot, retrieval settings, token budgets, answer parser, and generation settings for each paired comparison.
- No gold-answer leakage into query construction, retrieval, claim extraction, or context construction.
- Use a documented fixed subset when compute limits prevent running the full benchmark; do not change the subset between compared methods.
- To match the original paper's multiple-choice protocol more closely, run one original option ordering plus four shuffled option orderings and average the results.

### 7.2 Metrics and analysis

**Primary metrics**

- **Multiple-choice accuracy (%):** `number of correct answers / number of evaluated questions × 100`.
- **Latency:** mean and median elapsed time in seconds per question. Record end-to-end latency and, where possible, stage-level latency.

**Quantitative analysis**

- Accuracy breakdown by dataset and method.
- Question-level pairwise win/loss comparison between methods.
- Accuracy-versus-latency trade-off.
- For `P_0` versus `P`, report the paired accuracy difference and the latency difference under identical conditions.

**Qualitative analysis**

- Successful multi-hop cases where graph connections help combine evidence from multiple documents.
- Failure cases caused by missing retrieval evidence, sparse/disconnected graphs, incorrect entity merging/splitting, bad triples, or misleading summaries.

---

## 8. Original-paper implementation and compute notes

The paper reports the following average time per question across the evaluated QA benchmarks for its original implementation:

| Stage | Average time (seconds) |
|---|---:|
| Claim extraction | 121.75 |
| Triple extraction | 116.82 |
| Graph construction | 5.14 |
| Graph summarization | 39.98 |
| Final generation | 1.62 |

These figures sum to approximately 285 seconds per question and illustrate that LLM-based extraction and triple generation dominate the original pipeline's cost. The paper also describes parallel document processing as a way to reduce the estimated end-to-end time, and reports continuous batching with vLLM on MMLU validation as reducing sequential processing time from 245.31 to 118.69 seconds. Treat these as measurements from the paper's hardware and implementation, not as guaranteed timings for the project environment.

For its full evaluation, the paper reports using NVIDIA L40S and A40 GPUs, and H100 GPUs when available, with approximately 1,750 GPU-hours for one complete run of all experiments and benchmarks.

---

## 9. Implementation checklist

### `P_0` — original CLAIMS

- [ ] Use the original multi-corpus retrieval and chunking pipeline.
- [ ] Apply question rewriting and HyDE candidate-answer explanation.
- [ ] Perform two-pass claim extraction and within-document claim deduplication.
- [ ] Extract one RDF triple per claim and implement all three sequential fallbacks.
- [ ] Use entity embeddings + UPGMA with threshold 0.8.
- [ ] Isolate numeric entities when more than half their characters are numeric.
- [ ] Build an undirected multigraph with claim-bearing, relevance-scored edges.
- [ ] Select the top 10 initial claims, generate one-hop test summaries, rerank, and prune overlapping one-hop neighbors.
- [ ] Summarize connected components from the outermost layer inward, processing each claim once per root.
- [ ] Apply K-Means context compression above the 2,000-token threshold, recursively if required.
- [ ] Concatenate root summaries in relevance order and run final QA.
- [ ] Enforce structured answer extraction and preserve document-level source attribution.

### `P` — simplified CLAIMS

- [ ] Keep retrieval, extraction, triple generation, graph semantics, layerwise summarization, compression, and QA fixed relative to `P_0`.
- [ ] Replace UPGMA entity clustering with normalized exact-match / heuristic matching.
- [ ] Select roots directly by claim relevance (top-k).
- [ ] Skip preliminary neighborhood test summaries, their secondary reranking, and root-overlap pruning.
- [ ] Record any deviation from these settings as a separate ablation rather than changing several components at once.

### Shared logging

- [ ] Store claim, triple, document, chunk/span, and validation metadata.
- [ ] Save retrieved document IDs and ranks for every question.
- [ ] Save graph nodes/edges, selected roots, root scores, and summaries.
- [ ] Record per-stage latency, token counts, final prompt size, raw model output, parsed option, and correctness.
- [ ] Save random seeds, option permutations, model versions, and corpus/index versions.

---

## 10. References

1. Guan, L., Huang, Y., & Liu, J. (2026). *Biomedical Question Answering via Multi-Level Summarization on a Local Knowledge Graph*. Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 16338–16364. [ACL Anthology](https://aclanthology.org/2026.acl-long.743/) · [PDF](https://aclanthology.org/2026.acl-long.743.pdf) · DOI: [10.18653/v1/2026.acl-long.743](https://doi.org/10.18653/v1/2026.acl-long.743).
2. Uploaded presentation: *NLP Slide (1).pdf*, Group 2, slides 9–18 (dataset selection, data protocol, CLAIMS architecture, method simplifications, and proposed experiments).

