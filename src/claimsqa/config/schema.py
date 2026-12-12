"""Experiment configuration schema (contracts/experiment-config.md). Validated before any model
loads (FR-024)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_BACKBONE = "mistral-7b-instruct-v0.1"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(_Strict):
    kind: Literal["llm", "embedder", "reranker", "ner"] = "llm"
    backend: Literal["vllm", "hf", "fake"] = "vllm"
    repo: str = ""
    revision: str | None = None  # optional; resolved commit hash is recorded in the manifest
    local_path: str | None = None  # offline Kaggle: attached model directory
    precision: Literal["awq4", "gptq4", "nf4", "fp16", "fp32"] = "awq4"
    max_model_len: int = 8192
    device: str | None = None
    gpu_memory_utilization: float = 0.85
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    batch_size: int = 16


class ModelsConfig(_Strict):
    pipeline_llm: str = DEFAULT_BACKBONE
    qa_models: list[str] = Field(default_factory=lambda: [DEFAULT_BACKBONE])
    embedder: str = "bge-large-en-v1.5"
    reranker: str = "bge-reranker-v2-gemma"
    ner: str = "en_core_sci_scibert"


class GenerationConfig(_Strict):
    temperature: float = 0.0
    max_new_tokens: dict[str, int] = Field(default_factory=lambda: {
        "rewrite": 256, "hyde": 512, "claims": 1024, "triple": 128, "entity": 64,
        "relation": 32, "test_summary": 512, "summary": 512, "qa": 512, "extract": 16,
    })


BGE_QUERY_INSTRUCTION = "Represent this question for searching relevant passages: "


class ChunkingConfig(_Strict):
    """Paper App. A.1. `llamaindex` uses LlamaIndex's own splitters (as the paper did); `builtin`
    is an equivalent dependency-free implementation for CPU tests."""
    splitter: Literal["llamaindex", "builtin"] = "llamaindex"
    chunk_size: int = 1000            # Simple Wikipedia + textbooks: SentenceSplitter(1000, 200)
    chunk_overlap: int = 200
    final_max_tokens: int = 1024      # every input re-split by SentenceSplitter to <= 1024 tokens
    final_overlap: int = 200          # LlamaIndex SentenceSplitter default
    semantic_buffer_size: int = 1     # PMC full text: sentence-by-sentence semantic chunking
    semantic_breakpoint_percentile: int = 95


class RetrievalConfig(_Strict):
    per_source_k: int = 3             # "we retrieve 3 documents from each of these sources"
    rrf_k: int = 60                   # LlamaIndex QueryFusionRetriever reciprocal_rerank
    candidate_pool: int | None = 20   # results per retriever before fusion, then trim to top k
    unit: Literal["chunk", "document"] = "chunk"  # local corpora: top 3 chunks (PubMed: 3 articles)
    chunks_per_doc: int = 1           # only for unit=document
    # LlamaIndex's HuggingFaceEmbedding prepends this to queries for BAAI/bge-*-en models
    dense_query_instruction: str = BGE_QUERY_INSTRUCTION


class PubMedConfig(_Strict):
    base_url: str = "https://glkb.dcmb.med.umich.edu/api"
    search_route: str = "search/semantic_search"
    # GLKB swagger: GET /search/semantic_search?query=&limit=&level=  (checked 2026-12-10);
    # the response is a list of [pmid, title, abstract]
    params: dict[str, Any] = Field(default_factory=dict)   # e.g. {"level": ...}; unset = GLKB default
    query_param: str = "query"
    top_k_param: str = "limit"
    idconv_url: str = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
    bioc_url: str = (
        "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode"
    )
    retries: int = 3
    timeout_s: float = 30.0
    min_interval_s: float = 0.4
    offline_only: bool = False
    max_chunks_per_doc: int | None = None
    articles: int = 3                 # GLKB articles per question (`limit`)
    # chunks kept from the pooled chunks of those articles, ranked by BM25 + dense + RRF like
    # textbooks/StatPearls (docs/experiment-scope.md); None = every chunk (the paper's procedure)
    top_chunks: int | None = 6
    # GLKB API key: only the NAME of the environment variable lives in the config (the value is
    # loaded from a Kaggle secret by the CLI); it is sent to base_url requests only, never to NCBI.
    api_key_env: str = "GLKB_API_KEY"
    api_key_header: str | None = "Authorization"   # None = do not send as a header
    api_key_prefix: str = "Bearer "                 # e.g. "" for a plain X-API-Key header
    api_key_param: str | None = None                # send as this query parameter instead


class QAConfig(_Strict):
    max_context_tokens: int = 6000


class CompressionConfig(_Strict):
    trigger_tokens: int = 2000
    tokens_per_cluster: int = 1000
    max_rounds: int = 5


class HardwareConfig(_Strict):
    required_accelerator: Literal["T4x2", "T4", "P100", "any"] = "T4x2"
    allow_accelerator_mismatch: bool = False


class ArmConfig(_Strict):
    name: str
    method: str
    settings: dict[str, Any] = Field(default_factory=dict)


VariedFactor = Literal["arm", "qa_model", "corpus_level", "k"]
DatasetName = Literal["pubmedqa", "medqa", "mmlu", "mmlu_val"]


class SampleConfig(_Strict):
    """Stratified question samples (data/sampling.py). A dataset not listed uses all questions.

    `sizes`: the sample drawn per dataset (read from the file prepare-data wrote, else computed
    deterministically). `take`: use only the first N questions of that run order. Samples are
    interleaved across strata, so a prefix is itself a stratified sample, and every question in
    it already has prefetched PubMed results."""
    sizes: dict[str, int] = Field(default_factory=dict)
    take: dict[str, int] = Field(default_factory=dict)
    seed: int = 2026

    @model_validator(mode="after")
    def _check_take(self) -> SampleConfig:
        for ds, n in self.take.items():
            if n < 1:
                raise ValueError(f"sample.take.{ds} must be >= 1")
            if ds in self.sizes and n > self.sizes[ds]:
                raise ValueError(f"sample.take.{ds} ({n}) exceeds sample.sizes.{ds} "
                                 f"({self.sizes[ds]})")
        return self


class ExperimentConfig(_Strict):
    experiment: str
    purpose: Literal["report", "dev"] = "report"
    seed: int = 42
    orderings: Literal[1, 5] = 5
    schedule: Literal["ordering_rounds", "item_order"] = "ordering_rounds"
    datasets: list[DatasetName] = Field(default_factory=lambda: ["pubmedqa", "medqa", "mmlu"])
    question_list: str = "full"
    sample: SampleConfig = Field(default_factory=SampleConfig)
    corpus_level: Literal["L1", "L2", "L3", "L4", "T", "TP"] = "L4"
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    model_registry: dict[str, ModelSpec] = Field(default_factory=dict)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    pubmed: PubMedConfig = Field(default_factory=PubMedConfig)
    qa: QAConfig = Field(default_factory=QAConfig)
    compression: CompressionConfig = Field(default_factory=CompressionConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    prompts_version: str = "v1"
    deviations: list[str] = Field(default_factory=list)
    plugins: list[str] = Field(default_factory=list)
    arms: list[ArmConfig]
    varied_factor: VariedFactor = "arm"
    variants: list[Any] = Field(default_factory=list)
    default_backbone: str = DEFAULT_BACKBONE
    units_per_batch: int = 1
    # Latency experiment (Exp 4): one question at a time, models loaded and warmed up before the
    # first question, each method answered separately, and a cache of its own that must start
    # empty, so every stage time is the stage's own compute (no loading, queueing or waiting).
    strict_latency: bool = False

    @model_validator(mode="after")
    def _validate(self) -> ExperimentConfig:
        problems: list[str] = []
        names = [a.name for a in self.arms]
        if len(set(names)) != len(names):
            problems.append(f"arm names must be unique: {names}")
        if not self.arms:
            problems.append("at least one arm is required")
        used = {self.models.pipeline_llm, *self.models.qa_models, self.models.embedder,
                self.models.reranker, self.models.ner}
        if self.varied_factor == "qa_model":
            used |= {str(v) for v in self.variants}
        for m in sorted(used):
            if m not in self.model_registry:
                problems.append(f"model {m!r} is not in model_registry "
                                f"(known: {sorted(self.model_registry)})")
        if self.purpose == "report" and "mmlu_val" in self.datasets:
            problems.append("mmlu_val is a development set and cannot be used in a report "
                            "config (set purpose: dev)")
        # Backbone rule (FR-019): only Exp 2 (varied_factor qa_model) changes the QA model.
        if self.models.pipeline_llm != self.default_backbone:
            problems.append(f"models.pipeline_llm must be the default backbone "
                            f"{self.default_backbone!r}")
        if self.varied_factor != "qa_model" and self.models.qa_models != [self.default_backbone]:
            problems.append(f"models.qa_models must be [{self.default_backbone!r}] unless "
                            "varied_factor is qa_model (Experiment 2)")
        if self.varied_factor == "arm" and self.variants:
            problems.append("variants must be empty when varied_factor is 'arm'")
        if self.varied_factor != "arm" and not self.variants:
            problems.append(f"varied_factor {self.varied_factor!r} requires variants")
        if self.varied_factor == "corpus_level":
            bad = [v for v in self.variants if v not in ("L1", "L2", "L3", "L4", "T", "TP")]
            if bad:
                problems.append(f"corpus_level variants must be L1..L4, T or TP: {bad}")
        if self.varied_factor == "k":
            bad = [v for v in self.variants if not isinstance(v, int) or v < 1]
            if bad:
                problems.append(f"k variants must be integers >= 1: {bad}")
        for a in self.arms:
            k = a.settings.get("k")
            if k is not None and (not isinstance(k, int) or k < 1):
                problems.append(f"arm {a.name}: k must be an integer >= 1")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def llm_spec(self, name: str) -> ModelSpec:
        return self.model_registry[name]
