"""B2: reranked claim-only RAG. Shared cached claims (identical to P_0/P), cross-document
normalized duplicates removed, top `top_n_claims` listed as `- claim` in relevance order; the
lowest-relevance claims are dropped until the context fits (flag `truncated`). No graph."""

from __future__ import annotations

from claimsqa.components.claim_extraction import norm
from claimsqa.components.relevance import rank_by_relevance
from claimsqa.methods.base import Method, MethodSettings, WorkUnitView, register_method
from claimsqa.records.schemas import MethodOutput


@register_method("claim_rag")
class ClaimRAG(Method):
    class Settings(MethodSettings):
        top_n_claims: int = 30

    def build_context(self, unit: WorkUnitView) -> MethodOutput:
        tools = self.tools
        claims = tools.unit_claims(unit)
        with tools.timer("context"):
            seen: set[str] = set()
            uniq = []
            for c in rank_by_relevance(claims):  # keep the highest-relevance copy
                k = norm(c.text)
                if k not in seen:
                    seen.add(k)
                    uniq.append(c)
            top = uniq[:self.settings.top_n_claims]
            kept = list(top)
            flags: list[str] = []
            budget = tools.config.qa.max_context_tokens
            while True:
                context = "\n".join(f"- {c.text}" for c in kept)
                n_tok = tools.tokenizer.count(context)
                if n_tok <= budget or not kept:
                    break
                kept.pop()
                if "truncated" not in flags:
                    flags.append("truncated")
        artifacts = {"claims": [{"claim_id": c.claim_id, "text": c.text,
                                 "doc_id": c.source_document_id, "chunk_id": c.retrieved_chunk_id,
                                 "relevance": c.relevance} for c in claims],
                     "selected": [c.claim_id for c in top], "included": [c.claim_id for c in kept]}
        return MethodOutput(method=self.name, settings_hash=self.settings.settings_hash(),
                            context=context, context_tokens=n_tok, artifacts=artifacts,
                            attribution=sorted({c.source_document_id for c in kept}), flags=flags,
                            stats={"n_claims": len(claims), "n_unique_claims": len(uniq),
                                   "n_included": len(kept)})
