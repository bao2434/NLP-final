# Report: exp4_roots (`exp4_roots-34e8aabe`)

- Coverage: **complete**; data: subset merged; orderings averaged: 1
- Config hash: `30ab962adfa2`; seed 42; question list hash `80967eda18c8` (100 questions)
- Models: mistral-7b-instruct-v0.1 = casperhansen/mistral-7b-instruct-v0.1-awq@7f363fc644, bge-large-en-v1.5 = BAAI/bge-large-en-v1.5@d4aa6901d3, bge-reranker-v2-gemma = BAAI/bge-reranker-v2-gemma@1787044f8b, en_core_sci_scibert = en_core_sci_scibert@package:0.
- Corpus: statpearls 8f62f36330, textbooks c66c6ed65e, wiki_simple 1254d0ecd4
- Shared-retrieval check: passed
- Deviations: Corpus: MedQA textbooks + PubMed only (Simple Wikipedia and StatPearls not used, for compute); 4-bit AWQ quantization of all generative 7-8B models (vLLM); Qwen3-8B run with thinking mode disabled (enable_thinking=false); Datasets loaded from the MIRAGE benchmark release; Authored prompts (not in paper): question rewrite, triple repair, entity pair, relation; Outermost-layer claims keep their original text (summarization starts at the second-outermost layer)

## Accuracy

| label | dataset | accuracy_avg | acc_ord0 | n | parse_failures | retrieval_failures | errors |
|---|---|---|---|---|---|---|---|
| P0[k=10] | mmlu | 0.4800 | 0.4800 | 100 | 0 | 0 | 0 |
| P0[k=5] | mmlu | 0.4800 | 0.4800 | 100 | 0 | 0 | 0 |
| P[k=10] | mmlu | 0.4800 | 0.4800 | 100 | 0 | 0 | 0 |
| P[k=5] | mmlu | 0.4800 | 0.4800 | 100 | 0 | 0 | 0 |


## Accuracy by MMLU topic

| label | topic | accuracy_avg |
|---|---|---|
| P0[k=10] | anatomy | 0.5000 |
| P0[k=10] | clinical_knowledge | 0.4400 |
| P0[k=10] | college_biology | 0.6154 |
| P0[k=10] | college_medicine | 0.4375 |
| P0[k=10] | medical_genetics | 0.6667 |
| P0[k=10] | professional_medicine | 0.4000 |
| P0[k=5] | anatomy | 0.5000 |
| P0[k=5] | clinical_knowledge | 0.4000 |
| P0[k=5] | college_biology | 0.7692 |
| P0[k=5] | college_medicine | 0.3750 |
| P0[k=5] | medical_genetics | 0.5556 |
| P0[k=5] | professional_medicine | 0.4400 |
| P[k=10] | anatomy | 0.4167 |
| P[k=10] | clinical_knowledge | 0.4000 |
| P[k=10] | college_biology | 0.6923 |
| P[k=10] | college_medicine | 0.4375 |
| P[k=10] | medical_genetics | 0.6667 |
| P[k=10] | professional_medicine | 0.4400 |
| P[k=5] | anatomy | 0.4167 |
| P[k=5] | clinical_knowledge | 0.4000 |
| P[k=5] | college_biology | 0.7692 |
| P[k=5] | college_medicine | 0.3125 |
| P[k=5] | medical_genetics | 0.5556 |
| P[k=5] | professional_medicine | 0.5200 |


## Latency (seconds; one question at a time, models preloaded, waiting excluded; cache hits charged their measured compute time)

| label | mean_end_to_end | median_end_to_end | lat_query_prep | lat_retrieval | lat_claim_extraction | lat_relevance | lat_triple_extraction | lat_graph | lat_root_selection | lat_summarization | lat_final_compression | lat_attribution | lat_qa | lat_answer_extraction | lat_context_build |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0[k=10] | 638.0454 | 582.6351 | 10.5802 | 1.0218 | 130.9054 | 5.5451 | 49.8334 | 0.2747 | 35.9548 | 396.1237 | 0.0108 | 1.4363 | 5.2747 | 1.0800 | 620.0887 |
| P0[k=5] | 510.1112 | 455.2605 | 10.5802 | 1.0218 | 130.9054 | 5.5451 | 49.8334 | 0.2747 | 27.7256 | 277.9779 | 0.0065 | 1.3202 | 3.8703 | 1.0459 | 493.5929 |
| P[k=10] | 277.6506 | 247.0607 | 10.5802 | 1.0218 | 130.9054 | 5.5451 | 49.8334 | 0.0085 | 0.0001 | 71.6119 | 0.0120 | 1.2294 | 5.8603 | 1.0378 | 259.1504 |
| P[k=5] | 249.9111 | 231.5710 | 10.5802 | 1.0218 | 130.9054 | 5.5451 | 49.8334 | 0.0085 | 0.0002 | 46.7841 | 0.0057 | 1.0347 | 3.1392 | 1.0482 | 234.1217 |


## Latency per stage (seconds)

| label | stage | n | mean_s | median_s | p90_s |
|---|---|---|---|---|---|
| P0[k=10] | query_prep | 100 | 10.5800 | 10.3190 | 14.6970 |
| P0[k=10] | retrieval | 100 | 1.0220 | 0.7490 | 2.1850 |
| P0[k=10] | claim_extraction | 100 | 130.9050 | 131.9810 | 163.8200 |
| P0[k=10] | relevance | 100 | 5.5450 | 4.8510 | 8.2540 |
| P0[k=10] | triple_extraction | 100 | 49.8330 | 45.6230 | 69.6700 |
| P0[k=10] | graph | 100 | 0.2750 | 0.2620 | 0.3790 |
| P0[k=10] | root_selection | 100 | 35.9550 | 36.0280 | 43.6810 |
| P0[k=10] | summarization | 100 | 396.1240 | 336.1390 | 829.3430 |
| P0[k=10] | final_compression | 100 | 0.0110 | 0.0110 | 0.0150 |
| P0[k=10] | attribution | 100 | 1.4360 | 1.5250 | 1.8210 |
| P0[k=10] | qa | 100 | 5.2750 | 2.9380 | 12.7570 |
| P0[k=10] | answer_extraction | 100 | 1.0800 | 1.0850 | 1.1900 |
| P0[k=10] | context_build | 100 | 620.0890 | 561.4730 | 1057.9310 |
| P0[k=10] | end_to_end | 100 | 638.0450 | 582.6350 | 1082.9570 |
| P0[k=5] | query_prep | 100 | 10.5800 | 10.3190 | 14.6970 |
| P0[k=5] | retrieval | 100 | 1.0220 | 0.7490 | 2.1850 |
| P0[k=5] | claim_extraction | 100 | 130.9050 | 131.9810 | 163.8200 |
| P0[k=5] | relevance | 100 | 5.5450 | 4.8510 | 8.2540 |
| P0[k=5] | triple_extraction | 100 | 49.8330 | 45.6230 | 69.6700 |
| P0[k=5] | graph | 100 | 0.2750 | 0.2620 | 0.3790 |
| P0[k=5] | root_selection | 100 | 27.7260 | 28.1720 | 33.5040 |
| P0[k=5] | summarization | 100 | 277.9780 | 217.5640 | 549.2970 |
| P0[k=5] | final_compression | 100 | 0.0070 | 0.0060 | 0.0100 |
| P0[k=5] | attribution | 100 | 1.3200 | 1.2540 | 1.7700 |
| P0[k=5] | qa | 100 | 3.8700 | 2.2590 | 9.1050 |
| P0[k=5] | answer_extraction | 100 | 1.0460 | 1.0490 | 1.1860 |
| P0[k=5] | context_build | 100 | 493.5930 | 436.0170 | 777.7770 |
| P0[k=5] | end_to_end | 100 | 510.1110 | 455.2610 | 804.8940 |
| P[k=10] | query_prep | 100 | 10.5800 | 10.3190 | 14.6970 |
| P[k=10] | retrieval | 100 | 1.0220 | 0.7490 | 2.1850 |
| P[k=10] | claim_extraction | 100 | 130.9050 | 131.9810 | 163.8200 |
| P[k=10] | relevance | 100 | 5.5450 | 4.8510 | 8.2540 |
| P[k=10] | triple_extraction | 100 | 49.8330 | 45.6230 | 69.6700 |
| P[k=10] | graph | 100 | 0.0080 | 0.0040 | 0.0050 |
| P[k=10] | root_selection | 100 | 0.0000 | 0.0000 | 0.0000 |
| P[k=10] | summarization | 100 | 71.6120 | 37.2880 | 164.5210 |
| P[k=10] | final_compression | 100 | 0.0120 | 0.0100 | 0.0190 |
| P[k=10] | attribution | 100 | 1.2290 | 1.2150 | 1.7720 |
| P[k=10] | qa | 100 | 5.8600 | 3.0800 | 12.8200 |
| P[k=10] | answer_extraction | 100 | 1.0380 | 1.0450 | 1.1870 |
| P[k=10] | context_build | 100 | 259.1500 | 226.8130 | 377.3330 |
| P[k=10] | end_to_end | 100 | 277.6510 | 247.0610 | 398.1070 |
| P[k=5] | query_prep | 100 | 10.5800 | 10.3190 | 14.6970 |
| P[k=5] | retrieval | 100 | 1.0220 | 0.7490 | 2.1850 |
| P[k=5] | claim_extraction | 100 | 130.9050 | 131.9810 | 163.8200 |
| P[k=5] | relevance | 100 | 5.5450 | 4.8510 | 8.2540 |
| P[k=5] | triple_extraction | 100 | 49.8330 | 45.6230 | 69.6700 |
| P[k=5] | graph | 100 | 0.0080 | 0.0040 | 0.0050 |
| P[k=5] | root_selection | 100 | 0.0000 | 0.0000 | 0.0000 |
| P[k=5] | summarization | 100 | 46.7840 | 23.7620 | 123.9450 |
| P[k=5] | final_compression | 100 | 0.0060 | 0.0050 | 0.0090 |
| P[k=5] | attribution | 100 | 1.0350 | 0.9490 | 1.5410 |
| P[k=5] | qa | 100 | 3.1390 | 2.0090 | 6.9250 |
| P[k=5] | answer_extraction | 100 | 1.0480 | 1.0560 | 1.1840 |
| P[k=5] | context_build | 100 | 234.1220 | 217.7150 | 318.1880 |
| P[k=5] | end_to_end | 100 | 249.9110 | 231.5710 | 334.7720 |


## Accuracy vs latency

| label | accuracy | n | mean_end_to_end |
|---|---|---|---|
| P0[k=10] | 0.4800 | 100 | 638.0454 |
| P0[k=5] | 0.4800 | 100 | 510.1112 |
| P[k=10] | 0.4800 | 100 | 277.6506 |
| P[k=5] | 0.4800 | 100 | 249.9111 |


## by_k

| variant | arm | accuracy | n | mean_latency | median_latency | lat_query_prep | lat_retrieval | lat_claim_extraction | lat_relevance | lat_triple_extraction | lat_graph | lat_root_selection | lat_summarization | lat_final_compression | lat_attribution | lat_qa | lat_answer_extraction | lat_context_build |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k=10 | P | 0.4800 | 100 | 277.6506 | 247.0607 | 10.5802 | 1.0218 | 130.9054 | 5.5451 | 49.8334 | 0.0085 | 0.0001 | 71.6119 | 0.0120 | 1.2294 | 5.8603 | 1.0378 | 259.1504 |
| k=10 | P0 | 0.4800 | 100 | 638.0454 | 582.6351 | 10.5802 | 1.0218 | 130.9054 | 5.5451 | 49.8334 | 0.2747 | 35.9548 | 396.1237 | 0.0108 | 1.4363 | 5.2747 | 1.0800 | 620.0887 |
| k=5 | P | 0.4800 | 100 | 249.9111 | 231.5710 | 10.5802 | 1.0218 | 130.9054 | 5.5451 | 49.8334 | 0.0085 | 0.0002 | 46.7841 | 0.0057 | 1.0347 | 3.1392 | 1.0482 | 234.1217 |
| k=5 | P0 | 0.4800 | 100 | 510.1112 | 455.2605 | 10.5802 | 1.0218 | 130.9054 | 5.5451 | 49.8334 | 0.2747 | 27.7256 | 277.9779 | 0.0065 | 1.3202 | 3.8703 | 1.0459 | 493.5929 |


## Win/loss

| pair | pairs | P0[k=10]_wins | P0[k=5]_wins | both_correct | both_wrong | P[k=10]_wins | P[k=5]_wins |
|---|---|---|---|---|---|---|---|
| P0[k=10]_vs_P0[k=5] | 100 | 7.0000 | 7.0000 | 41 | 45 |  |  |
| P0[k=10]_vs_P[k=10] | 100 | 7.0000 |  | 41 | 45 | 7.0000 |  |
| P0[k=10]_vs_P[k=5] | 100 | 9.0000 |  | 39 | 43 |  | 9.0000 |
| P0[k=5]_vs_P[k=10] | 100 |  | 8.0000 | 40 | 44 | 8.0000 |  |
| P0[k=5]_vs_P[k=5] | 100 |  | 7.0000 | 41 | 45 |  | 7.0000 |
| P[k=10]_vs_P[k=5] | 100 |  |  | 41 | 45 | 7.0000 | 7.0000 |


## Graph statistics and projection

```json
{
  "P0[k=10]": {
    "component_claims_mean": 36.45363888888889,
    "component_claims_max": 142.0,
    "layers_max": 17.0,
    "prompt5_calls_per_unit": 156.3
  },
  "P0[k=5]": {
    "component_claims_mean": 39.0735,
    "component_claims_max": 142.0,
    "layers_max": 14.0,
    "prompt5_calls_per_unit": 92.61
  },
  "P[k=10]": {
    "component_claims_mean": 6.861999999999999,
    "component_claims_max": 74.0,
    "layers_max": 10.0,
    "prompt5_calls_per_unit": 36.09
  },
  "P[k=5]": {
    "component_claims_mean": 6.942,
    "component_claims_max": 74.0,
    "layers_max": 7.0,
    "prompt5_calls_per_unit": 18.15
  },
  "projection": {
    "mean_seconds_per_unit": 1675.71824788,
    "remaining_units": 0.0,
    "projected_gpu_hours_remaining": 0.0,
    "projected_gpu_hours_total": 46.547729107777776
  }
}
```
