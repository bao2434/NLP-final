# Report: exp1_overall (`exp1_overall-94c4c2c6`)

- Coverage: **complete**; data: subset merged; orderings averaged: 1
- Config hash: `045f693a2ad2`; seed 42; question list hash `188379d6fd71` (900 questions)
- Models: bge-large-en-v1.5 = BAAI/bge-large-en-v1.5@d4aa6901d3, bge-reranker-v2-gemma = BAAI/bge-reranker-v2-gemma@1787044f8b, mistral-7b-instruct-v0.1 = casperhansen/mistral-7b-instruct-v0.1-awq@7f363fc644, en_core_sci_scibert = en_core_sci_scibert@package:0.
- Corpus: statpearls 8f62f36330, textbooks c66c6ed65e, wiki_simple 1254d0ecd4
- Shared-retrieval check: passed
- Deviations: Corpus: MedQA textbooks + PubMed only (Simple Wikipedia and StatPearls not used, for compute); 4-bit AWQ quantization of all generative 7-8B models (vLLM); Qwen3-8B run with thinking mode disabled (enable_thinking=false); Datasets loaded from the MIRAGE benchmark release; Authored prompts (not in paper): question rewrite, triple repair, entity pair, relation; Outermost-layer claims keep their original text (summarization starts at the second-outermost layer)

## Accuracy

| label | dataset | accuracy_avg | acc_ord0 | n | parse_failures | retrieval_failures | errors |
|---|---|---|---|---|---|---|---|
| B0 | medqa | 0.4200 | 0.4200 | 300 | 0 | 0 | 0 |
| B0 | mmlu | 0.5100 | 0.5100 | 300 | 0 | 0 | 0 |
| B0 | pubmedqa | 0.3733 | 0.3733 | 300 | 0 | 0 | 0 |
| B1 | medqa | 0.3800 | 0.3800 | 300 | 0 | 0 | 0 |
| B1 | mmlu | 0.2733 | 0.2733 | 300 | 0 | 0 | 0 |
| B1 | pubmedqa | 0.5767 | 0.5767 | 300 | 0 | 0 | 0 |
| B2 | medqa | 0.4967 | 0.4967 | 300 | 0 | 0 | 0 |
| B2 | mmlu | 0.5533 | 0.5533 | 300 | 0 | 0 | 0 |
| B2 | pubmedqa | 0.5233 | 0.5233 | 300 | 0 | 0 | 0 |
| P | medqa | 0.4300 | 0.4300 | 300 | 0 | 0 | 0 |
| P | mmlu | 0.5200 | 0.5200 | 300 | 0 | 0 | 0 |
| P | pubmedqa | 0.6133 | 0.6133 | 300 | 0 | 0 | 0 |
| P0 | medqa | 0.4233 | 0.4233 | 300 | 0 | 0 | 0 |
| P0 | mmlu | 0.5067 | 0.5067 | 300 | 0 | 0 | 0 |
| P0 | pubmedqa | 0.5467 | 0.5467 | 300 | 0 | 0 | 0 |


## Accuracy by MMLU topic

| label | topic | accuracy_avg |
|---|---|---|
| B0 | anatomy | 0.4324 |
| B0 | clinical_knowledge | 0.5479 |
| B0 | college_biology | 0.5500 |
| B0 | college_medicine | 0.5532 |
| B0 | medical_genetics | 0.5357 |
| B0 | professional_medicine | 0.4533 |
| B1 | anatomy | 0.1351 |
| B1 | clinical_knowledge | 0.2329 |
| B1 | college_biology | 0.4000 |
| B1 | college_medicine | 0.3191 |
| B1 | medical_genetics | 0.3214 |
| B1 | professional_medicine | 0.2667 |
| B2 | anatomy | 0.3784 |
| B2 | clinical_knowledge | 0.5342 |
| B2 | college_biology | 0.6750 |
| B2 | college_medicine | 0.5957 |
| B2 | medical_genetics | 0.6786 |
| B2 | professional_medicine | 0.5200 |
| P | anatomy | 0.4324 |
| P | clinical_knowledge | 0.4384 |
| P | college_biology | 0.6250 |
| P | college_medicine | 0.6170 |
| P | medical_genetics | 0.7143 |
| P | professional_medicine | 0.4533 |
| P0 | anatomy | 0.4324 |
| P0 | clinical_knowledge | 0.4932 |
| P0 | college_biology | 0.6000 |
| P0 | college_medicine | 0.5532 |
| P0 | medical_genetics | 0.6786 |
| P0 | professional_medicine | 0.4133 |


## Latency (seconds) - NOT comparable

Several questions ran at once and shared GPU batches, so these times depend on what ran alongside. They only show roughly where time goes. For latency, use the latency experiment (Exp 4).

| label | mean_end_to_end | median_end_to_end | lat_qa | lat_answer_extraction | lat_context_build | lat_query_prep | lat_retrieval | lat_rerank | lat_claim_extraction | lat_relevance | lat_triple_extraction | lat_graph | lat_root_selection | lat_summarization | lat_final_compression | lat_attribution |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 18.0583 | 16.8922 | 10.5071 | 7.5512 | 0.0001 |  |  |  |  |  |  |  |  |  |  |  |
| B1 | 25.4026 | 21.1907 | 10.5071 | 7.7822 | 4.5042 | 0.0000 | 2.6091 | 4.4914 |  |  |  |  |  |  |  |  |
| B2 | 199.9179 | 189.7545 | 10.5071 | 4.6454 | 182.1563 | 0.0000 | 2.6091 |  | 175.8734 | 6.2780 |  |  |  |  |  |  |
| P | 490.4323 | 432.0393 | 10.0950 | 5.7135 | 472.0147 | 0.0000 | 2.6091 |  | 175.8734 | 6.2780 | 116.0851 | 0.0070 | 0.0001 | 172.5236 | 0.0168 | 1.2231 |
| P0 | 982.9254 | 856.8328 | 10.0299 | 5.6550 | 964.6314 | 0.0000 | 2.6091 |  | 175.8734 | 6.2780 | 116.0851 | 0.3828 | 61.3101 | 603.2567 | 0.0134 | 1.4257 |


## P_0 vs P (paired)

| dataset | pairs | acc_P0 | acc_P | acc_diff | latency_diff_mean |
|---|---|---|---|---|---|
| medqa | 300 | 0.4233 | 0.4300 | -0.0067 | 568.9750 |
| mmlu | 300 | 0.5067 | 0.5200 | -0.0133 | 441.7355 |
| pubmedqa | 300 | 0.5467 | 0.6133 | -0.0667 | 466.7689 |


## Win/loss

| pair | pairs | B0_wins | B1_wins | both_correct | both_wrong | B2_wins | P_wins | P0_wins |
|---|---|---|---|---|---|---|---|---|
| B0_vs_B1 | 900 | 205.0000 | 183.0000 | 186 | 326 |  |  |  |
| B0_vs_B2 | 900 | 92.0000 |  | 299 | 336 | 173.0000 |  |  |
| B0_vs_P | 900 | 109.0000 |  | 282 | 322 |  | 187.0000 |  |
| B0_vs_P0 | 900 | 114.0000 |  | 277 | 343 |  |  | 166.0000 |
| B1_vs_B2 | 900 |  | 151.0000 | 218 | 277 | 254.0000 |  |  |
| B1_vs_P | 900 |  | 103.0000 | 266 | 328 |  | 203.0000 |  |
| B1_vs_P0 | 900 |  | 113.0000 | 256 | 344 |  |  | 187.0000 |
| B2_vs_P | 900 |  |  | 366 | 325 | 106.0000 | 103.0000 |  |
| B2_vs_P0 | 900 |  |  | 335 | 320 | 137.0000 |  | 108.0000 |
| P_vs_P0 | 900 |  |  | 351 | 339 |  | 118.0000 | 92.0000 |


## Graph statistics and projection

```json
{
  "P": {
    "component_claims_mean": 7.39788888888889,
    "component_claims_max": 98.0,
    "layers_max": 12.0,
    "prompt5_calls_per_unit": 41.11555555555555
  },
  "P0": {
    "component_claims_mean": 35.61480952380952,
    "component_claims_max": 169.0,
    "layers_max": 17.0,
    "prompt5_calls_per_unit": 148.5077777777778
  },
  "projection": {
    "mean_seconds_per_unit": 1716.7364783933335,
    "remaining_units": 0.0,
    "projected_gpu_hours_remaining": 0.0,
    "projected_gpu_hours_total": 429.1841195983334
  }
}
```
