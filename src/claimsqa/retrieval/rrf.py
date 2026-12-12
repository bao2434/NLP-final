from __future__ import annotations


def rrf(ranked_lists: list[list], k: int = 60) -> list[tuple]:
    """Reciprocal rank fusion as in LlamaIndex QueryFusionRetriever (mode="reciprocal_rerank"):
    score(d) = sum 1/(k + rank) with 0-based ranks. Ties -> first-seen order."""
    scores: dict = {}
    first_seen: dict = {}
    pos = 0
    for lst in ranked_lists:
        for rank, item in enumerate(lst):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            if item not in first_seen:
                first_seen[item] = pos
                pos += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
