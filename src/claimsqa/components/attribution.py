"""Document-level source attribution: documents of the claims processed under the kept roots,
reranked against the final context."""

from __future__ import annotations

from claimsqa.models.encoders import Reranker
from claimsqa.records.schemas import RetrievedChunk


def attribute(doc_ids: list[str], hits: list[RetrievedChunk], context: str,
              reranker: Reranker) -> list[dict]:
    texts: dict[str, list[str]] = {}
    for h in hits:
        if h.doc_id in doc_ids:
            texts.setdefault(h.doc_id, []).append(h.text)
    docs = sorted(texts)
    if not docs or not context.strip():
        return [{"doc_id": d, "score": None} for d in docs]
    scores = reranker.score(context, ["\n".join(texts[d]) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda x: (-x[1], x[0]))
    return [{"doc_id": d, "score": s} for d, s in ranked]
