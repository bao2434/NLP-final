"""B1: flat RAG. All retrieved chunks reranked against the question; the top `top_k_chunks`
are concatenated as `[i] (source: title) text`. Whole chunks only: the lowest-relevance chunks are
dropped until the context fits `qa.max_context_tokens` (flag `truncated`)."""

from __future__ import annotations

from claimsqa.methods.base import Method, MethodSettings, WorkUnitView, register_method
from claimsqa.records.schemas import MethodOutput


@register_method("flat_rag")
class FlatRAG(Method):
    class Settings(MethodSettings):
        top_k_chunks: int = 5

    def build_context(self, unit: WorkUnitView) -> MethodOutput:
        tools = self.tools
        hits = unit.retrieval.hits if unit.retrieval else []
        with tools.timer("rerank"):
            scores = tools.relevance.score_texts(tools.relevance_query(unit),
                                                 [h.text for h in hits])
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))[:self.settings.top_k_chunks]
        budget = tools.config.qa.max_context_tokens
        flags: list[str] = []
        with tools.timer("context"):
            kept = list(order)
            while True:
                entries = [f"[{n}] ({hits[i].source}: {hits[i].title}) {hits[i].text}"
                           for n, i in enumerate(kept, start=1)]
                context = "\n\n".join(entries)
                n_tok = tools.tokenizer.count(context)
                if n_tok <= budget or not kept:
                    break
                kept.pop()  # drop the lowest-relevance whole chunk
                if "truncated" not in flags:
                    flags.append("truncated")
        artifacts = {"chunks": [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "source": h.source,
                                 "score": s} for h, s in zip(hits, scores)],
                     "selected": [hits[i].chunk_id for i in order],
                     "included": [hits[i].chunk_id for i in kept], "context_tokens": n_tok}
        return MethodOutput(method=self.name, settings_hash=self.settings.settings_hash(),
                            context=context, context_tokens=n_tok, artifacts=artifacts,
                            attribution=sorted({hits[i].doc_id for i in kept}), flags=flags,
                            stats={"n_chunks": len(hits), "n_included": len(kept)})
