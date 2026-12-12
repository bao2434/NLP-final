"""Shared, cached building blocks handed to every method (contracts/method-plugin.md).

One Toolkit per run; `begin_unit()` resets the per-unit memo so shared work (claim extraction,
relevance, triples, graphs, root summaries) is computed once per unit and reused by every arm,
while each arm's latency still includes the original compute time of that shared work.
"""

from __future__ import annotations

import time  # noqa: F401
from dataclasses import dataclass, field
from typing import Any, Callable

from claimsqa.components.claim_extraction import ClaimExtractor
from claimsqa.components.compression import Compressor
from claimsqa.components.entity_matching import get_matcher
from claimsqa.components.graph import LocalGraph, build_graph
from claimsqa.components.layerwise import LayerwiseSummarizer
from claimsqa.components.relevance import Relevance, relevance_query
from claimsqa.components.triple_extraction import TripleExtractor
from claimsqa.config.schema import ExperimentConfig
from claimsqa.methods.base import WorkUnitView
from claimsqa.models.generator import GenParams
from claimsqa.models.registry import ModelHub
from claimsqa.prompts import Prompts
from claimsqa.records.schemas import Claim, RootSummary
from claimsqa.runner.cache import Cache, make_key
from claimsqa.runner.timing import Timer, charge_cached


@dataclass
class Toolkit:
    config: ExperimentConfig
    hub: ModelHub
    cache: Cache
    prompts: Prompts
    timer: Timer = field(default_factory=Timer)
    artifacts: dict[str, Any] = field(default_factory=dict)
    # key -> (value, own stage seconds, nested shared keys)
    _memo: dict[str, tuple[Any, dict[str, float], list[str]]] = field(default_factory=dict)
    _charged: set[str] = field(default_factory=set)       # shared keys already in this arm
    _computing: list[dict[str, dict[str, float]]] = field(default_factory=list)

    # ---- models (lazy)
    @property
    def generator(self):
        return self.hub.llm(self.config.models.pipeline_llm)

    @property
    def tokenizer(self):
        return self.hub.tokenizer()

    @property
    def embedder(self):
        return self.hub.embedder()

    @property
    def reranker(self):
        return self.hub.reranker()

    @property
    def ner(self):
        return self.hub.ner()

    def gen_params(self, stage: str) -> GenParams:
        return GenParams(self.config.generation.max_new_tokens.get(stage, 512),
                         self.config.generation.temperature, self.config.seed)

    # ---- components
    @property
    def claims(self) -> ClaimExtractor:
        return ClaimExtractor(self.generator, self.prompts,
                              self.config.generation.max_new_tokens.get("claims", 1024),
                              self.config.seed)

    @property
    def triples(self) -> TripleExtractor:
        return TripleExtractor(self.generator, self.prompts, _LazyNER(self.hub),
                               self.config.generation.max_new_tokens, self.config.seed)

    @property
    def relevance(self) -> Relevance:
        return Relevance(self.reranker)

    @property
    def compressor(self) -> Compressor:
        return Compressor(self.embedder, self.generator, self.prompts, self.tokenizer,
                          self.config.compression, self.config.seed,
                          self.config.generation.max_new_tokens.get("summary", 512))

    def summarizer(self, trigger_tokens: int | None = None) -> LayerwiseSummarizer:
        return LayerwiseSummarizer(
            self.generator, self.prompts, self.compressor, self.tokenizer,
            trigger_tokens or self.config.compression.trigger_tokens,
            self.config.generation.max_new_tokens.get("summary", 512), self.config.seed)

    def matcher(self, name: str, threshold: float = 0.8):
        return get_matcher(name, self.embedder if name == "upgma" else None, threshold)

    # ---- per-unit sharing
    def begin_unit(self) -> None:
        self._memo.clear()
        self._charged.clear()

    def begin_arm(self) -> Timer:
        self.timer = Timer()
        self.artifacts = {}
        self._charged = set()
        return self.timer

    def shared(self, key: str, fn: Callable[[], Any]) -> Any:
        """Compute once per unit; later callers are charged the original compute seconds.

        Each shared result is charged at most once per arm, together with the shared results it
        was built from (triples include claims; a graph includes triples), so a method that asks
        for the claims and then for a graph built on them pays for the claims once."""
        if key in self._memo:
            added = self._charge(key)
            if self._computing:
                self._computing[-1][key] = added
            return self._memo[key][0]
        before = dict(self.timer.stages)
        self._computing.append({})
        try:
            value = fn()
        finally:
            children = self._computing.pop()
        total = {k: v - before.get(k, 0.0) for k, v in self.timer.stages.items()
                 if v - before.get(k, 0.0) > 0}
        own = dict(total)
        for contrib in children.values():
            for k, v in contrib.items():
                own[k] = own.get(k, 0.0) - v
        self._memo[key] = (value, {k: v for k, v in own.items() if v > 1e-9}, list(children))
        self._charged.add(key)
        if self._computing:
            self._computing[-1][key] = total
        return value

    def _charge(self, key: str) -> dict[str, float]:
        """Charge a memoized result (and what it was built from) to this arm, once."""
        if key in self._charged:
            return {}
        self._charged.add(key)
        _, own, children = self._memo[key]
        added: dict[str, float] = {}
        for child in children:
            for k, v in self._charge(child).items():
                added[k] = added.get(k, 0.0) + v
        for stage, secs in own.items():
            self.timer.stages[stage] += secs
            self.timer.cache_hits.add(stage)
            added[stage] = added.get(stage, 0.0) + secs
            if self.timer.on_stage is not None:  # monitoring: shared with an earlier method
                try:
                    self.timer.on_stage(f"{stage} (reused)", secs)
                except Exception:
                    pass
        return added

    def relevance_query(self, unit: WorkUnitView) -> str:
        return relevance_query(unit.question_text, unit.options)

    def unit_claims(self, unit: WorkUnitView) -> list[Claim]:
        """Shared two-pass claim extraction over all retrieved chunks, with relevance scores."""
        def run() -> list[Claim]:
            hits = unit.retrieval.hits if unit.retrieval else []
            with self.timer("claim_extraction"):
                claims = self.claims.extract(hits)
            with self.timer("relevance"):
                return self.relevance.score_claims(claims, self.relevance_query(unit))
        return self.shared("claims", run)

    def unit_triples(self, unit: WorkUnitView) -> list[Claim]:
        def run() -> list[Claim]:
            claims = self.unit_claims(unit)
            with self.timer("triple_extraction"):
                return self.triples.extract(claims)
        return self.shared("triples", run)

    def unit_graph(self, unit: WorkUnitView, matcher: str, threshold: float) -> LocalGraph:
        def run() -> LocalGraph:
            claims = self.unit_triples(unit)
            with self.timer("graph"):
                return build_graph(claims, self.matcher(matcher, threshold))
        return self.shared(f"graph:{matcher}:{threshold}", run)

    def _root_key(self, graph: LocalGraph, root_id: str, trigger: int) -> str:
        key_parts = [graph.graph_hash(), root_id, trigger, self.config.compression.model_dump(),
                     self.prompts.hash("layerwise_summary"), self.generator.fingerprint,
                     self.config.generation.max_new_tokens.get("summary", 512)]
        return make_key("root_summary", key_parts)

    def root_summary(self, graph: LocalGraph, root_id: str, trigger: int) -> RootSummary:
        """Cached by (graph hash, root, settings, prompt hashes) - independent of k (Exp 4)."""
        return self.root_summaries(graph, [root_id], trigger)[0]

    def root_summaries(self, graph: LocalGraph, root_ids: list[str],
                       trigger: int, label: str = "") -> list[RootSummary]:
        """Like root_summary for several roots; the uncached ones are summarized together in
        one batched pass (same prompts per root). Each is cached on its own, charged an equal
        share of the batch time."""
        out: dict[str, RootSummary] = {}
        missing: list[str] = []
        for r in root_ids:
            got = self.cache.get(self._root_key(graph, r, trigger))
            if got is not None:
                charge_cached(got[1])
                out[r] = RootSummary.model_validate(got[0])
            elif r not in missing:
                missing.append(r)
        if missing:
            t0 = time.perf_counter()
            done = self.summarizer(trigger).summarize_many(graph, missing, label)
            share = (time.perf_counter() - t0) / len(missing)
            for r, rs in zip(missing, done):
                self.cache.put(self._root_key(graph, r, trigger), "root_summary",
                               rs.model_dump(mode="json"), share)
                out[r] = rs
        return [out[r] for r in root_ids]


class _LazyNER:
    """Loads the NER model only if the last triple fallback is actually reached."""

    def __init__(self, hub: ModelHub):
        self.hub = hub

    def entities(self, text: str) -> list[str]:
        return self.hub.ner().entities(text)
