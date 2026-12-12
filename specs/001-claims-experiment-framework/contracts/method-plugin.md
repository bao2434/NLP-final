# Contract: Method plugin interface

A method turns one gold-free work unit into a QA context. Adding a method = adding one module;
no existing file changes (FR-015, SC-005).

```python
# claimsqa/methods/base.py  (contract, signatures only)
class MethodSettings(pydantic.BaseModel):          # subclass per method; frozen
    model_config = ConfigDict(frozen=True, extra="forbid")

class Method(abc.ABC):
    name: ClassVar[str]
    Settings: ClassVar[type[MethodSettings]]
    needs_retrieval: ClassVar[bool] = True

    def __init__(self, settings: MethodSettings, tools: "Toolkit") -> None: ...

    @abc.abstractmethod
    def build_context(self, unit: "WorkUnitView") -> "MethodOutput": ...

def register_method(name: str) -> Callable[[type[Method]], type[Method]]: ...
def get_method(name: str) -> type[Method]: ...      # KeyError lists valid names
def list_methods() -> dict[str, type[Method]]: ...
```

## Inputs

`WorkUnitView` (read-only): `qid`, `dataset`, `topic`, `question_text`, `options` (relabeled for this
ordering), `ordering_index`, `prepared_query`, `retrieval` (`RetrievalResult`). **No gold label.**

`Toolkit` (shared, cached, deterministic; same instance for all arms in a unit):

| Member | Purpose |
|---|---|
| `generator` | pipeline LLM: `generate(prompts: list[Prompt], params) -> list[str]` (batched, cached) |
| `prompts` | versioned template loader: `prompts.render(name, **vars)` |
| `tokenizer` | `count(text)`, `truncate(text, n)` |
| `embedder` | `embed(texts) -> np.ndarray` (normalized) |
| `reranker` | `score(query, passages) -> list[float]` |
| `claims` | `extract(chunks) -> list[Claim]` (two-pass + within-doc dedup, cached) |
| `triples` | `extract(claims) -> list[Claim]` with fallbacks |
| `graph` | builders: `build(claims, matcher) -> LocalGraph`; matchers `exact_norm`, `upgma` |
| `summarizer` | layerwise summarizer + `compress(texts, budget)` |
| `artifacts` | `put(name, json_obj)` → saved in MethodOutput.artifacts |
| `timer` | `with tools.timer("stage"):` records stage latency |
| `config` | read-only global settings (seed, budgets) |

## Output

`MethodOutput` (see data-model): `context` (str, the evidence block), `artifacts`, `attribution`,
`flags`, `stage_timings`. The runner — not the method — builds the final QA prompt, runs QA and
answer extraction, scores, and writes records.

## Rules

1. Must be deterministic given the unit, settings, and toolkit (no unseeded randomness; use
   `tools.config.seed`).
2. Must not perform network I/O or read files outside the toolkit.
3. Must not mutate the unit or shared toolkit state other than through `artifacts`/`timer`.
4. Settings must declare every tunable value with a default (FR-013).
5. Each method fits its own context into `qa.max_context_tokens` (CLAIMS: recursive K-Means
   compression; B1: drop lowest-relevance chunks; B2: drop lowest-relevance claims). As a safety
   net only, the runner cuts any context still over budget and flags `truncated`.

## Registered methods (this feature)

| Name | Settings (defaults) |
|---|---|
| `no_retrieval` (B0) | — (`needs_retrieval=False`; QA prompt omits the `Contexts:` line) |
| `flat_rag` (B1) | `top_k_chunks=5` (reranked chunks concatenated into the context) |
| `claim_rag` (B2) | `top_n_claims=30` |
| `claims` (P_0 / P via settings) | `entity_matcher: upgma\|exact_norm`, `upgma_threshold=0.8`, `root_selector: paper\|topk`, `k=10` (P_0: number of initial candidates before test summary/rerank/pruning, final roots ≤ k; P: number of roots), `prune_overlap: bool`, `test_summary: bool`, `compression_trigger=2000`; summarization is always per root over the full reachable component, starting at the second-outermost layer |
| `example_top3_chunks` | `n=3` (extensibility demo) |

Arms `P0` and `P` are config presets of `claims`:
`P0 = {entity_matcher: upgma, root_selector: paper, test_summary: true, prune_overlap: true}`;
`P = {entity_matcher: exact_norm, root_selector: topk, test_summary: false, prune_overlap: false}`.

## Example: adding RAPTOR (future)

```python
# claimsqa/methods/raptor.py
@register_method("raptor")
class Raptor(Method):
    class Settings(MethodSettings):
        tree_depth: int = 3
        cluster_threshold: float = 0.1
        top_k_nodes: int = 10
    def build_context(self, unit):
        chunks = [h.text for h in unit.retrieval.hits]
        # embed → cluster → tools.generator summaries per level → collapsed-tree retrieval
        ...
        return MethodOutput(method="raptor", context=..., artifacts={"tree": ...}, ...)
```
Then add `{name: RAPTOR, method: raptor, settings: {...}}` to an experiment's `arms`.
