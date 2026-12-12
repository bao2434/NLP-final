"""Local corpus retrievers (paper App. A.1, LlamaIndex semantics): BM25 for Simple Wikipedia;
BM25 + dense fused with reciprocal rank fusion for textbooks and StatPearls. Each retriever returns
its top `pool` chunks (default = per_source_k, like `similarity_top_k`), and the source returns the
top `per_source_k` chunks (unit="chunk", LlamaIndex nodes) or the best chunk(s) of the top
`per_source_k` documents (unit="document"). The configured pool is 20: each retriever's top 20
are fused with RRF and the result trimmed to the top 3.

There is deliberately no de-duplication of chunks across sources: duplicates are resolved later
at the entity level, where one matcher merges the entities of every claim from every retrieved
chunk of every source (components/graph.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from claimsqa.corpora.indexes import ChunkStore, load_bm25, load_dense, read_meta
from claimsqa.records.schemas import RetrievedChunk
from claimsqa.retrieval.rrf import rrf


def _pick_chunks(store: ChunkStore, ranked: list[tuple[int, float]],
                 per_source_k: int) -> list[RetrievedChunk]:
    ranked = ranked[:per_source_k]
    rows = store.get_rows([r for r, _ in ranked])
    return [RetrievedChunk(chunk_id=row["chunk_id"], doc_id=row["doc_id"], source=row["source"],
                           title=row["title"] or "", rank=i, score=float(s), fused_rank=i,
                           text=row["text"])
            for i, (row, (_, s)) in enumerate(zip(rows, ranked), start=1)]


def _pick(store: ChunkStore, ranked: list[tuple[int, float]], per_source_k: int, unit: str,
          chunks_per_doc: int) -> list[RetrievedChunk]:
    if unit == "chunk":
        return _pick_chunks(store, ranked, per_source_k)
    return _pick_documents(store, ranked, per_source_k, chunks_per_doc)


def _pick_documents(store: ChunkStore, ranked: list[tuple[int, float]], per_source_k: int,
                    chunks_per_doc: int) -> list[RetrievedChunk]:
    rows = store.get_rows([r for r, _ in ranked])
    score_of = dict(ranked)
    docs: list[str] = []
    taken: dict[str, int] = {}
    hits: list[RetrievedChunk] = []
    for fused_rank, row in enumerate(rows, start=1):
        doc = row["doc_id"]
        if doc not in taken:
            if len(docs) >= per_source_k:
                continue
            docs.append(doc)
            taken[doc] = 0
        if taken[doc] >= chunks_per_doc:
            continue
        taken[doc] += 1
        hits.append(RetrievedChunk(chunk_id=row["chunk_id"], doc_id=doc, source=row["source"],
                                   title=row["title"] or "", rank=docs.index(doc) + 1,
                                   score=float(score_of[row["row"]]), fused_rank=fused_rank,
                                   text=row["text"]))
    return hits


class BM25Source:
    def __init__(self, source: str, root: Path):
        self.source = source
        d = root / source
        if not (d / "chunks.jsonl").exists():
            raise FileNotFoundError(f"corpus {source!r} not built at {d}; run build-corpus")
        self.store = ChunkStore(d / "chunks.jsonl", readonly=True)
        self.meta = read_meta(d)
        self.bm25 = load_bm25(d, self.meta)

    def search(self, query: str, per_source_k: int = 3, pool: int | None = None,
               chunks_per_doc: int = 1, unit: str = "chunk", **_: object) -> list[RetrievedChunk]:
        pool = _pool(pool, per_source_k, unit)
        return _pick(self.store, self.bm25.search(query, pool), per_source_k, unit,
                     chunks_per_doc)


def _pool(pool: int | None, per_source_k: int, unit: str) -> int:
    if pool:
        return pool
    return per_source_k if unit == "chunk" else 100  # documents need candidates to group


class HybridSource(BM25Source):
    def __init__(self, source: str, root: Path):
        super().__init__(source, root)
        self.dense = load_dense(root / source, self.meta)

    def search(self, query: str, per_source_k: int = 3, pool: int | None = None,
               chunks_per_doc: int = 1, embed: Callable[[list[str]], np.ndarray] | None = None,
               rrf_k: int = 60, unit: str = "chunk", query_instruction: str = "",
               **_: object) -> list[RetrievedChunk]:
        if embed is None:
            raise ValueError("hybrid retrieval needs an embedder")
        pool = _pool(pool, per_source_k, unit)
        bm = [r for r, _ in self.bm25.search(query, pool)]
        de = [r for r, _ in self.dense.search(embed([query_instruction + query])[0], pool)]
        return _pick(self.store, rrf([bm, de], rrf_k), per_source_k, unit, chunks_per_doc)
