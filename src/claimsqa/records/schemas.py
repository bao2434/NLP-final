"""Pipeline entity types (data-model.md). All JSON-serializable pydantic models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PreparedQuery(_Frozen):
    rewritten_question: str
    hyde_choice: str | None
    hyde_explanation: str
    query_text: str
    query_hash: str


class Chunk(_Frozen):
    chunk_id: str  # {source}:{doc_id}:{n}
    doc_id: str
    source: str
    title: str = ""
    text: str
    char_span: tuple[int, int] = (0, 0)
    n_tokens: int = 0


class RetrievedChunk(_Frozen):
    chunk_id: str
    doc_id: str
    source: str
    title: str = ""
    rank: int  # per source, 1-based
    score: float
    fused_rank: int | None = None
    text: str


class RetrievalResult(_Frozen):
    query_hash: str
    corpus_level: Literal["L1", "L2", "L3", "L4", "T", "TP"]
    hits: list[RetrievedChunk]
    pubmed_status: Literal["ok", "cached", "failed", "not_in_level"]

    @property
    def ref(self) -> str:
        return f"{self.query_hash}@{self.corpus_level}"


class Triple(_Frozen):
    subject: str
    predicate: str
    object: str
    method: Literal["direct", "repair", "entity_relation", "scispacy"]
    raw_outputs: list[str] = Field(default_factory=list)

    @field_validator("subject", "predicate", "object")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("triple fields must be non-empty")
        return v.strip()


class Claim(_Frozen):
    claim_id: str  # {chunk_id}#c{n}
    text: str
    source_document_id: str
    retrieved_chunk_id: str
    extraction_pass: Literal[1, 2]
    triple: Triple | None = None
    triple_flags: list[str] = Field(default_factory=list)
    relevance: float | None = None


class Entity(_Frozen):
    entity_id: str
    canonical: str
    surface_forms: list[str]
    matcher: Literal["upgma", "exact_norm"]
    is_numeric: bool = False


class RootSelection(_Frozen):
    strategy: Literal["paper", "topk"]
    k: int
    candidates: list[dict[str, Any]]
    test_summaries: list[dict[str, Any]] = Field(default_factory=list)
    pruned: list[str] = Field(default_factory=list)
    roots: list[dict[str, Any]]
    flags: list[str] = Field(default_factory=list)


class RootSummary(_Frozen):
    root_claim_id: str
    layers: list[list[str]]
    node_summaries: dict[str, str]
    compression_events: list[dict[str, Any]] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    summary: str


class MethodOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: str
    settings_hash: str = ""
    context: str = ""
    context_tokens: int = 0
    qa_prompt: Literal["qa", "qa_no_context"] = "qa"
    artifacts: dict[str, Any] = Field(default_factory=dict)
    attribution: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    stage_timings: dict[str, float] = Field(default_factory=dict)
    cache_hits: list[str] = Field(default_factory=list)


class PredictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    qid: str
    ordering_index: int
    arm: str
    qa_model: str
    variant: str = ""
    member: str | None = None
    dataset: str
    topic: str | None = None
    retrieval_ref: str | None = None
    method_output_ref: str | None = None
    prompt: str | None = None
    prompt_tokens: int | None = None
    raw_output: str | None = None
    extraction_raw: str | None = None
    parsed_option: str | None = None
    parsed_option_original: str | None = None
    latency: dict[str, float] = Field(default_factory=dict)
    tokens: dict[str, dict[str, int]] = Field(default_factory=dict)
    cache_hits: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    status: Literal["done", "failed_retrieval", "error"]
    error_message: str | None = None

    def key(self) -> tuple:
        return record_key(self.run_id, self.qid, self.ordering_index, self.arm, self.qa_model,
                          self.variant)


def record_key(run_id: str, qid: str, ordering_index: int, arm: str, qa_model: str,
               variant: str = "") -> tuple:
    return (run_id, qid, int(ordering_index), arm, qa_model, variant)


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="allow")

    run_id: str
    experiment: str
    created_at: str
    resolved_config: dict[str, Any]
    config_hash: str
    config_hash_no_shard: str = ""
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    corpus_versions: dict[str, Any] = Field(default_factory=dict)
    index_hashes: dict[str, Any] = Field(default_factory=dict)
    prompt_hashes: dict[str, str] = Field(default_factory=dict)
    question_list: str = "full"
    question_list_hash: str = ""
    question_count: int = 0
    dataset_files: dict[str, str] = Field(default_factory=dict)
    orderings: dict[str, int] = Field(default_factory=dict)
    seed: int = 0
    code_version: str = ""
    deviations: list[str] = Field(default_factory=list)
    hardware: dict[str, Any] = Field(default_factory=dict)
    sessions: list[dict[str, Any]] = Field(default_factory=list)
    plan_id: str | None = None
    member: str | None = None
    shard: dict[str, Any] | None = None
