# Report: exp3_corpus (`exp3_corpus-4bdea583`)

- Coverage: **complete**; data: subset merged; orderings averaged: 1
- Config hash: `d7754f27d720`; seed 42; question list hash `cd527658214b` (300 questions)
- Models: bge-large-en-v1.5 = BAAI/bge-large-en-v1.5@d4aa6901d3, mistral-7b-instruct-v0.1 = casperhansen/mistral-7b-instruct-v0.1-awq@7f363fc644, bge-reranker-v2-gemma = BAAI/bge-reranker-v2-gemma@1787044f8b, en_core_sci_scibert = en_core_sci_scibert@package:0.
- Corpus: statpearls 8f62f36330, textbooks c66c6ed65e, wiki_simple 1254d0ecd4
- Shared-retrieval check: passed
- Deviations: Corpus: MedQA textbooks + PubMed only (Simple Wikipedia and StatPearls not used, for compute); 4-bit AWQ quantization of all generative 7-8B models (vLLM); Qwen3-8B run with thinking mode disabled (enable_thinking=false); Datasets loaded from the MIRAGE benchmark release; Authored prompts (not in paper): question rewrite, triple repair, entity pair, relation; Outermost-layer claims keep their original text (summarization starts at the second-outermost layer)

## Accuracy

| label | dataset | accuracy_avg | acc_ord0 | n | parse_failures | retrieval_failures | errors |
|---|---|---|---|---|---|---|---|
| P0[TP] | mmlu | 0.5033 | 0.5033 | 300 | 0 | 0 | 0 |
| P0[T] | mmlu | 0.5033 | 0.5033 | 300 | 0 | 0 | 0 |
| P[TP] | mmlu | 0.5200 | 0.5200 | 300 | 0 | 0 | 0 |
| P[T] | mmlu | 0.4967 | 0.4967 | 300 | 0 | 0 | 0 |


## Accuracy by MMLU topic

| label | topic | accuracy_avg |
|---|---|---|
| P0[TP] | anatomy | 0.4324 |
| P0[TP] | clinical_knowledge | 0.4932 |
| P0[TP] | college_biology | 0.6000 |
| P0[TP] | college_medicine | 0.5532 |
| P0[TP] | medical_genetics | 0.6429 |
| P0[TP] | professional_medicine | 0.4133 |
| P0[T] | anatomy | 0.4324 |
| P0[T] | clinical_knowledge | 0.4932 |
| P0[T] | college_biology | 0.5750 |
| P0[T] | college_medicine | 0.5745 |
| P0[T] | medical_genetics | 0.5714 |
| P0[T] | professional_medicine | 0.4400 |
| P[TP] | anatomy | 0.4324 |
| P[TP] | clinical_knowledge | 0.4384 |
| P[TP] | college_biology | 0.6250 |
| P[TP] | college_medicine | 0.6170 |
| P[TP] | medical_genetics | 0.7143 |
| P[TP] | professional_medicine | 0.4533 |
| P[T] | anatomy | 0.3784 |
| P[T] | clinical_knowledge | 0.5205 |
| P[T] | college_biology | 0.5000 |
| P[T] | college_medicine | 0.5745 |
| P[T] | medical_genetics | 0.6071 |
| P[T] | professional_medicine | 0.4400 |


## Latency (seconds) - NOT comparable

Several questions ran at once and shared GPU batches, so these times depend on what ran alongside. They only show roughly where time goes. For latency, use the latency experiment (Exp 4).

| label | mean_end_to_end | median_end_to_end | lat_query_prep | lat_retrieval | lat_claim_extraction | lat_relevance | lat_triple_extraction | lat_graph | lat_root_selection | lat_summarization | lat_final_compression | lat_attribution | lat_qa | lat_answer_extraction | lat_context_build |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0[TP] | 714.4834 | 628.6180 | 0.0000 | 0.0002 | 92.4731 | 5.6491 | 66.8835 | 0.3838 | 32.4147 | 508.4709 | 0.0121 | 1.8344 | 4.0795 | 2.2778 | 708.1258 |
| P0[T] | 358.7381 | 307.7479 | 0.0000 | 1.7416 | 43.7187 | 4.2435 | 37.8082 | 0.1890 | 44.7985 | 213.0295 | 0.0117 | 0.6218 | 8.7097 | 3.8615 | 344.4252 |
| P[TP] | 312.7716 | 287.7240 | 0.0000 | 0.0002 | 92.4731 | 5.6491 | 66.8835 | 0.0055 | 0.0001 | 139.5108 | 0.0117 | 1.8532 | 4.1579 | 2.2224 | 306.3911 |
| P[T] | 178.8719 | 141.9041 | 0.0000 | 1.7416 | 43.7187 | 4.2435 | 37.8082 | 0.0026 | 0.0001 | 78.4332 | 0.0139 | 0.6262 | 8.5521 | 3.7277 | 164.8504 |


## by_corpus_level

| variant | arm | accuracy | n | mean_latency | median_latency |
|---|---|---|---|---|---|
| T | P | 0.4967 | 300 | 178.8719 | 141.9041 |
| T | P0 | 0.5033 | 300 | 358.7381 | 307.7479 |
| TP | P | 0.5200 | 300 | 312.7716 | 287.7240 |
| TP | P0 | 0.5033 | 300 | 714.4834 | 628.6180 |


## Win/loss

| pair | pairs | P0[TP]_wins | P0[T]_wins | both_correct | both_wrong | P[TP]_wins | P[T]_wins |
|---|---|---|---|---|---|---|---|
| P0[TP]_vs_P0[T] | 300 | 36.0000 | 36.0000 | 115 | 113 |  |  |
| P0[TP]_vs_P[TP] | 300 | 25.0000 |  | 126 | 119 | 30.0000 |  |
| P0[TP]_vs_P[T] | 300 | 33.0000 |  | 118 | 118 |  | 31.0000 |
| P0[T]_vs_P[TP] | 300 |  | 32.0000 | 119 | 112 | 37.0000 |  |
| P0[T]_vs_P[T] | 300 |  | 25.0000 | 126 | 126 |  | 23.0000 |
| P[TP]_vs_P[T] | 300 |  |  | 129 | 124 | 27.0000 | 20.0000 |


## Graph statistics and projection

```json
{
  "P0[TP]": {
    "component_claims_mean": 35.08701190476191,
    "component_claims_max": 142.0,
    "layers_max": 17.0,
    "prompt5_calls_per_unit": 147.93666666666667
  },
  "P0[T]": {
    "component_claims_mean": 12.55274470899471,
    "component_claims_max": 84.0,
    "layers_max": 16.0,
    "prompt5_calls_per_unit": 49.45666666666666
  },
  "P[TP]": {
    "component_claims_mean": 6.759666666666667,
    "component_claims_max": 74.0,
    "layers_max": 10.0,
    "prompt5_calls_per_unit": 37.84
  },
  "P[T]": {
    "component_claims_mean": 4.465666666666667,
    "component_claims_max": 54.0,
    "layers_max": 8.0,
    "prompt5_calls_per_unit": 19.253333333333334
  },
  "projection": {
    "mean_seconds_per_unit": 1564.86489734,
    "remaining_units": 0.0,
    "projected_gpu_hours_remaining": 0.0,
    "projected_gpu_hours_total": 130.40540811166667
  }
}
```
