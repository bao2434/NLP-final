"""One relevance query per unit (question + options for the ordering), scored by the cached
reranker; shared by B1, B2, P_0 and P (research R16)."""

from __future__ import annotations

from claimsqa.models.encoders import Reranker
from claimsqa.prompts import format_options
from claimsqa.records.schemas import Claim


def relevance_query(question_text: str, options: dict[str, str]) -> str:
    return f"{question_text}\n{format_options(options)}"


class Relevance:
    def __init__(self, reranker: Reranker):
        self.reranker = reranker

    def score_texts(self, query: str, texts: list[str]) -> list[float]:
        return self.reranker.score(query, texts) if texts else []

    def score_claims(self, claims: list[Claim], query: str) -> list[Claim]:
        scores = self.score_texts(query, [c.text for c in claims])
        return [c.model_copy(update={"relevance": s}) for c, s in zip(claims, scores)]


def rank_by_relevance(claims: list[Claim]) -> list[Claim]:
    """Descending relevance; ties broken by claim_id for determinism."""
    return sorted(claims, key=lambda c: (-(c.relevance or 0.0), c.claim_id))
