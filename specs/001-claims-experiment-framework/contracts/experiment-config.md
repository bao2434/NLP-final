# Contract: Experiment configuration (YAML)

Validated by pydantic (`extra="forbid"`); invalid configs fail before any model loads (FR-024).
Files: `configs/base.yaml` (defaults) ← `configs/experiments/expN.yaml` ← `--set` overrides.

```yaml
# configs/base.yaml (abridged)
seed: 42
orderings: 5                      # 1 = single-order mode
datasets: [pubmedqa, medqa, mmlu]
question_list: full               # or path to subset file
corpus_level: L4
models:
  pipeline_llm: mistral-7b-instruct-v0.1
  qa_models: [mistral-7b-instruct-v0.1]
  embedder: bge-large-en-v1.5
  reranker: bge-reranker-v2-gemma
  ner: en_core_sci_scibert
model_registry:                   # name -> backend spec
  mistral-7b-instruct-v0.1:
    backend: vllm
    repo: casperhansen/mistral-7b-instruct-v0.1-awq
    revision: main                # optional; resolved commit hash is recorded in the manifest
    precision: awq4
    max_model_len: 8192
    device: cuda:0
  qwen3-8b:     {backend: vllm, repo: Qwen/Qwen3-8B-AWQ, precision: awq4,
                 chat_template_kwargs: {enable_thinking: false}}
  biomistral-7b: {backend: vllm, repo: BioMistral/BioMistral-7B-AWQ-QGS128-W4-GEMM,
                 precision: awq4}
generation: {temperature: 0.0, max_new_tokens: {claims: 1024, triple: 128, summary: 512, qa: 512}}
retrieval: {per_source_k: 3, rrf_k: 60}
pubmed:
  base_url: https://glkb.dcmb.med.umich.edu/api
  search_route: search/semantic_search
  params: {scope: abstract}
  retries: 3
  timeout_s: 30
  offline_only: false             # true = never call network; missing → failed_retrieval
qa: {max_context_tokens: 6000}
compression: {trigger_tokens: 2000, tokens_per_cluster: 1000, max_rounds: 5}
prompts_version: v1
deviations: ["4-bit AWQ quantization of generative models"]
```

```yaml
# configs/experiments/exp1.yaml
experiment: exp1_overall
varied_factor: arm
arms:
  - {name: B0, method: no_retrieval}
  - {name: B1, method: flat_rag, settings: {top_k_chunks: 5}}
  - {name: B2, method: claim_rag, settings: {top_n_claims: 30}}
  - {name: P0, method: claims, settings: {preset: P0, k: 10}}
  - {name: P,  method: claims, settings: {preset: P,  k: 10}}
```

```yaml
# configs/experiments/exp2.yaml — the ONLY experiment that changes the QA backbone
experiment: exp2_models
datasets: [mmlu]
varied_factor: qa_model
variants: [mistral-7b-instruct-v0.1, qwen3-8b, biomistral-7b]   # each variant sets models.qa_models=[v]
arms: [{name: B0, method: no_retrieval}, {name: P, method: claims, settings: {preset: P, k: 10}}]
# models.pipeline_llm stays mistral-7b-instruct-v0.1: the P context is built once with the default
# backbone and reused unchanged by every QA-model variant.
```

```yaml
# configs/experiments/exp3.yaml
experiment: exp3_corpus
datasets: [mmlu]
varied_factor: corpus_level
variants: [L1, L2, L3, L4]
arms: [{name: P, method: claims, settings: {preset: P, k: 10}}]
```

```yaml
# configs/experiments/exp4.yaml
experiment: exp4_roots
datasets: [mmlu]
varied_factor: k
variants: [5, 10, 15]
arms: [{name: P, method: claims, settings: {preset: P}}]
```

## Validation rules

- `models.pipeline_llm` and `models.qa_models` MUST equal the default backbone
  (`mistral-7b-instruct-v0.1`) in every experiment except where `varied_factor: qa_model` (Exp 2),
  where only `qa_models` varies via `variants`.
- `hardware.required_accelerator` (default `T4x2`) is checked before any model loads.

- Every `arms[].method` is registered; every `settings` validates against its `Settings`.
- Every model name exists in `model_registry`. `revision` is optional (default: the repo's default
  branch); no pinning is enforced. The commit hash actually loaded is recorded in the manifest.
- `varied_factor` matches exactly one field that differs across expanded variants; all other fields
  identical (constitution II) — enforced when expanding variants.
- `mmlu_val` cannot appear in a config whose `purpose` is `report` (FR-002).
- Arm names unique; `orderings ∈ {1, 5}`; `k ≥ 1`; `corpus_level ∈ {L1..L4}`.
