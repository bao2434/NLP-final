# Report: exp2_models (`exp2_models-10db6969`)

- Coverage: **complete**; data: subset merged; orderings averaged: 1
- Config hash: `3cc23cbf40e0`; seed 42; question list hash `cd527658214b` (300 questions)
- Models: mistral-7b-instruct-v0.1 = casperhansen/mistral-7b-instruct-v0.1-awq@7f363fc644, bge-reranker-v2-gemma = BAAI/bge-reranker-v2-gemma@1787044f8b, bge-large-en-v1.5 = BAAI/bge-large-en-v1.5@d4aa6901d3, en_core_sci_scibert = en_core_sci_scibert@package:0., biomistral-7b = BioMistral/BioMistral-7B-AWQ-QGS128-W4-GEMM@6739b645fb
- Corpus: statpearls 8f62f36330, textbooks c66c6ed65e, wiki_simple 1254d0ecd4
- Shared-retrieval check: passed
- Deviations: Corpus: MedQA textbooks + PubMed only (Simple Wikipedia and StatPearls not used, for compute); 4-bit AWQ quantization of all generative 7-8B models (vLLM); Qwen3-8B run with thinking mode disabled (enable_thinking=false); Datasets loaded from the MIRAGE benchmark release; Authored prompts (not in paper): question rewrite, triple repair, entity pair, relation; Outermost-layer claims keep their original text (summarization starts at the second-outermost layer)

## Accuracy

| label | dataset | accuracy_avg | acc_ord0 | n | parse_failures | retrieval_failures | errors |
|---|---|---|---|---|---|---|---|
| P0[qa=biomistral-7b] | mmlu | 0.5133 | 0.5133 | 300 | 0 | 0 | 0 |
| P0[qa=mistral-7b-instruct-v0.1] | mmlu | 0.5067 | 0.5067 | 300 | 0 | 0 | 0 |
| P[qa=biomistral-7b] | mmlu | 0.5267 | 0.5267 | 300 | 0 | 0 | 0 |
| P[qa=mistral-7b-instruct-v0.1] | mmlu | 0.5200 | 0.5200 | 300 | 0 | 0 | 0 |


## Accuracy by MMLU topic

| label | topic | accuracy_avg |
|---|---|---|
| P0[qa=biomistral-7b] | anatomy | 0.3514 |
| P0[qa=biomistral-7b] | clinical_knowledge | 0.4932 |
| P0[qa=biomistral-7b] | college_biology | 0.5500 |
| P0[qa=biomistral-7b] | college_medicine | 0.5745 |
| P0[qa=biomistral-7b] | medical_genetics | 0.6429 |
| P0[qa=biomistral-7b] | professional_medicine | 0.5067 |
| P0[qa=mistral-7b-instruct-v0.1] | anatomy | 0.4324 |
| P0[qa=mistral-7b-instruct-v0.1] | clinical_knowledge | 0.4932 |
| P0[qa=mistral-7b-instruct-v0.1] | college_biology | 0.6000 |
| P0[qa=mistral-7b-instruct-v0.1] | college_medicine | 0.5532 |
| P0[qa=mistral-7b-instruct-v0.1] | medical_genetics | 0.6786 |
| P0[qa=mistral-7b-instruct-v0.1] | professional_medicine | 0.4133 |
| P[qa=biomistral-7b] | anatomy | 0.3514 |
| P[qa=biomistral-7b] | clinical_knowledge | 0.4932 |
| P[qa=biomistral-7b] | college_biology | 0.5500 |
| P[qa=biomistral-7b] | college_medicine | 0.5745 |
| P[qa=biomistral-7b] | medical_genetics | 0.7143 |
| P[qa=biomistral-7b] | professional_medicine | 0.5333 |
| P[qa=mistral-7b-instruct-v0.1] | anatomy | 0.4324 |
| P[qa=mistral-7b-instruct-v0.1] | clinical_knowledge | 0.4384 |
| P[qa=mistral-7b-instruct-v0.1] | college_biology | 0.6250 |
| P[qa=mistral-7b-instruct-v0.1] | college_medicine | 0.6170 |
| P[qa=mistral-7b-instruct-v0.1] | medical_genetics | 0.7143 |
| P[qa=mistral-7b-instruct-v0.1] | professional_medicine | 0.4533 |


## Latency (seconds) - NOT comparable

Several questions ran at once and shared GPU batches, so these times depend on what ran alongside. They only show roughly where time goes. For latency, use the latency experiment (Exp 4).

| label | mean_end_to_end | median_end_to_end | lat_query_prep | lat_retrieval | lat_claim_extraction | lat_relevance | lat_triple_extraction | lat_graph | lat_root_selection | lat_summarization | lat_final_compression | lat_attribution | lat_qa | lat_answer_extraction | lat_context_build |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0[qa=biomistral-7b] | 707.2791 | 621.4463 | 0.0000 | 0.0002 | 93.8928 | 5.7024 | 66.9271 | 0.3758 | 32.1310 | 502.9817 | 0.0136 | 1.8466 | 2.9389 | 0.4653 | 703.8747 |
| P0[qa=mistral-7b-instruct-v0.1] | 710.0531 | 625.2114 | 0.0000 | 0.0002 | 93.8928 | 5.7024 | 66.9271 | 0.3758 | 32.1310 | 502.9817 | 0.0136 | 1.8466 | 3.9469 | 2.2313 | 703.8747 |
| P[qa=biomistral-7b] | 311.5139 | 285.2772 | 0.0000 | 0.0002 | 93.8928 | 5.7024 | 66.9271 | 0.0066 | 0.0001 | 139.5108 | 0.0131 | 1.8533 | 2.9389 | 0.6649 | 307.9099 |
| P[qa=mistral-7b-instruct-v0.1] | 314.2904 | 289.6120 | 0.0000 | 0.0002 | 93.8928 | 5.7024 | 66.9271 | 0.0066 | 0.0001 | 139.5108 | 0.0131 | 1.8533 | 4.1579 | 2.2224 | 307.9099 |


## exp2_models

| variant | P | P0 | P_minus_P0 |
|---|---|---|---|
| qa=biomistral-7b | 0.5267 | 0.5133 | 0.0133 |
| qa=mistral-7b-instruct-v0.1 | 0.5200 | 0.5067 | 0.0133 |


## Win/loss

| pair | pairs | P0[qa=biomistral-7b]_wins | P0[qa=mistral-7b-instruct-v0.1]_wins | both_correct | both_wrong | P[qa=biomistral-7b]_wins | P[qa=mistral-7b-instruct-v0.1]_wins |
|---|---|---|---|---|---|---|---|
| P0[qa=biomistral-7b]_vs_P0[qa=mistral-7b-instruct-v0.1] | 300 | 42.0000 | 40.0000 | 112 | 106 |  |  |
| P0[qa=biomistral-7b]_vs_P[qa=biomistral-7b] | 300 | 24.0000 |  | 130 | 118 | 28.0000 |  |
| P0[qa=biomistral-7b]_vs_P[qa=mistral-7b-instruct-v0.1] | 300 | 40.0000 |  | 114 | 104 |  | 42.0000 |
| P0[qa=mistral-7b-instruct-v0.1]_vs_P[qa=biomistral-7b] | 300 |  | 41.0000 | 111 | 101 | 47.0000 |  |
| P0[qa=mistral-7b-instruct-v0.1]_vs_P[qa=mistral-7b-instruct-v0.1] | 300 |  | 25.0000 | 127 | 119 |  | 29.0000 |
| P[qa=biomistral-7b]_vs_P[qa=mistral-7b-instruct-v0.1] | 300 |  |  | 121 | 107 | 37.0000 | 35.0000 |


## Graph statistics and projection

```json
{
  "P0[qa=biomistral-7b]": {
    "component_claims_mean": 35.07228174603174,
    "component_claims_max": 142.0,
    "layers_max": 17.0,
    "prompt5_calls_per_unit": 147.90666666666667
  },
  "P0[qa=mistral-7b-instruct-v0.1]": {
    "component_claims_mean": 35.07228174603174,
    "component_claims_max": 142.0,
    "layers_max": 17.0,
    "prompt5_calls_per_unit": 147.90666666666667
  },
  "P[qa=biomistral-7b]": {
    "component_claims_mean": 6.759666666666665,
    "component_claims_max": 74.0,
    "layers_max": 10.0,
    "prompt5_calls_per_unit": 37.84
  },
  "P[qa=mistral-7b-instruct-v0.1]": {
    "component_claims_mean": 6.759666666666666,
    "component_claims_max": 74.0,
    "layers_max": 10.0,
    "prompt5_calls_per_unit": 37.84
  },
  "projection": {
    "mean_seconds_per_unit": 2043.1364858866666,
    "remaining_units": 0.0,
    "projected_gpu_hours_remaining": 0.0,
    "projected_gpu_hours_total": 170.26137382388887
  }
}
```
