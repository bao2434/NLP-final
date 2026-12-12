"""CLAIMS: P_0 (faithful) and P (simplified) as presets of one method (constitution I).

P differs from P_0 ONLY in entity matching (exact normalized strings vs. UPGMA at 0.8) and root
selection (top-k by relevance used directly vs. test summaries + rerank + overlap pruning).
Every other step is shared and identical.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import model_validator

from claimsqa.components.attribution import attribute
from claimsqa.components.root_selection import PaperSelector, TopKSelector
from claimsqa.methods.base import Method, MethodSettings, WorkUnitView, register_method
from claimsqa.prompts import format_options
from claimsqa.records.schemas import MethodOutput

PRESETS: dict[str, dict[str, Any]] = {
    "P0": {"entity_matcher": "upgma", "root_selector": "paper", "test_summary": True,
           "prune_overlap": True},
    "P": {"entity_matcher": "exact_norm", "root_selector": "topk", "test_summary": False,
          "prune_overlap": False},
}


@register_method("claims")
class Claims(Method):
    class Settings(MethodSettings):
        preset: Literal["P0", "P"] | None = None
        entity_matcher: Literal["upgma", "exact_norm"] = "upgma"
        upgma_threshold: float = 0.8
        root_selector: Literal["paper", "topk"] = "paper"
        k: int = 10
        test_summary: bool = True
        prune_overlap: bool = True
        compression_trigger: int = 2000

        @model_validator(mode="before")
        @classmethod
        def _apply_preset(cls, data: Any) -> Any:
            if isinstance(data, dict) and data.get("preset"):
                preset = data["preset"]
                if preset not in PRESETS:
                    raise ValueError(f"unknown preset {preset!r}; valid: {sorted(PRESETS)}")
                # explicit settings override the preset (separately switchable ablations)
                return {**PRESETS[preset], **data}
            return data

        @model_validator(mode="after")
        def _check(self):
            if self.k < 1:
                raise ValueError("k must be >= 1")
            return self

    def build_context(self, unit: WorkUnitView) -> MethodOutput:
        s = self.settings
        tools = self.tools
        flags: list[str] = []
        claims = tools.unit_triples(unit)
        graph = tools.unit_graph(unit, s.entity_matcher, s.upgma_threshold)
        stats: dict[str, Any] = {"n_claims": len(claims), **graph.stats()}
        stats["n_triple_failed"] = sum(1 for c in claims if c.triple is None)
        stats["triple_methods"] = {m: sum(1 for c in claims if c.triple and c.triple.method == m)
                                   for m in ("direct", "repair", "entity_relation", "scispacy")}
        if graph.is_empty:
            flags.append("empty_graph")

        question = f"{unit.question_text}\n{format_options(unit.options)}"
        rq = tools.relevance_query(unit)
        with tools.timer("root_selection"):
            if s.root_selector == "paper":
                selector = PaperSelector(s.k, tools.generator, tools.prompts, tools.relevance,
                                         s.test_summary, s.prune_overlap,
                                         tools.config.generation.max_new_tokens.get(
                                             "test_summary", 512), tools.config.seed)
            else:
                selector = TopKSelector(s.k)
            selection = selector.select(graph, question, rq) if not graph.is_empty else None
        if selection is not None:
            flags += [f for f in selection.flags if f not in flags]
        elif "fewer_than_k_roots" not in flags:
            flags.append("fewer_than_k_roots")

        with tools.timer("summarization"):
            roots = [r["claim_id"] for r in (selection.roots if selection else [])]
            summaries = (tools.root_summaries(graph, roots, s.compression_trigger, s.preset or self.name)
                         if roots else [])
        texts = [rs.summary for rs in summaries]
        budget = tools.config.qa.max_context_tokens
        compression_events: list[dict] = []
        with tools.timer("final_compression"):
            if texts and sum(tools.tokenizer.count(t) for t in texts) > budget:
                res = tools.compressor.compress(texts, budget, ranks=list(range(len(texts))),
                                                label="final_context")
                texts = res.texts
                compression_events = res.events
                if res.truncated:
                    flags.append("truncated")
            context = "\n\n".join(texts)
            n_tok = tools.tokenizer.count(context)

        processed_docs = sorted({graph.claims[c].source_document_id
                                 for rs in summaries for layer in rs.layers for c in layer})
        with tools.timer("attribution"):
            attribution = attribute(processed_docs, unit.retrieval.hits if unit.retrieval else [],
                                    context, tools.reranker) if processed_docs else []

        stats.update({
            "n_roots": len(summaries),
            "component_claims_mean": (sum(rs.stats["component_claims"] for rs in summaries)
                                      / len(summaries)) if summaries else 0,
            "component_claims_max": max((rs.stats["component_claims"] for rs in summaries),
                                        default=0),
            "n_layers_max": max((rs.stats["n_layers"] for rs in summaries), default=0),
            "prompt5_calls": sum(rs.stats["prompt5_calls"] for rs in summaries),
            "compression_calls": sum(rs.stats["compression_calls"] for rs in summaries)
            + sum(e.get("n_clusters", 0) for e in compression_events),
        })
        artifacts = {
            "claims": [c.model_dump(mode="json") for c in claims],
            "entities": [e.model_dump(mode="json") for e in graph.entities.values()],
            "graph": graph.to_json(),
            "root_selection": selection.model_dump(mode="json") if selection else None,
            "root_summaries": [rs.model_dump(mode="json") for rs in summaries],
            "final_compression": compression_events,
            "attribution": attribution,
        }
        return MethodOutput(method=self.name, settings_hash=s.settings_hash(), context=context,
                            context_tokens=n_tok, artifacts=artifacts,
                            attribution=[a["doc_id"] for a in attribution], flags=flags,
                            stats=stats)
