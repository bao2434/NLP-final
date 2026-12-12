"""Retrieval orchestration (FR-007): every arm of a unit receives the identical RetrievalResult."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from claimsqa.config.schema import ExperimentConfig
from claimsqa.corpora.chunking import chunking_hash
from claimsqa.corpora.levels import DENSE_SOURCES, sources_for
from claimsqa.records.schemas import PreparedQuery, RetrievalResult, RetrievedChunk
from claimsqa.retrieval.local import BM25Source, HybridSource
from claimsqa.retrieval.pubmed_client import PubMedClient, PubMedError
from claimsqa.retrieval.pubmed_store import PubMedStore
from claimsqa.retrieval.rrf import rrf
from claimsqa.runner.cache import Cache, make_key

log = logging.getLogger(__name__)


def pubmed_hits(stored: dict, articles: int | None = None, top_chunks: int | None = None,
                query: str = "", embed: Callable[[list[str]], np.ndarray] | None = None,
                query_instruction: str = "", pool: int = 20,
                rrf_k: int = 60) -> list[RetrievedChunk]:
    """PubMed chunks for a unit. With `top_chunks` (docs/experiment-scope.md): the chunks of the
    first `articles` articles are pooled, ranked against the query by BM25 and by dense vectors
    (each list's top `pool`), fused with RRF, and the best `top_chunks` kept. Without it: every
    chunk (the paper's procedure)."""
    docs = stored.get("docs", [])[:articles] if articles else stored.get("docs", [])
    cands = [(doc, n, text) for doc in docs for n, text in enumerate(doc.get("chunks", []))]

    def hit(doc: dict, n: int, text: str, rank: int, score: float,
            fused: int | None = None) -> RetrievedChunk:
        return RetrievedChunk(chunk_id=f"pubmed:{doc['pmid']}:{n}", doc_id=doc["pmid"],
                              source="pubmed", title=doc.get("title", ""), rank=rank,
                              score=score, fused_rank=fused, text=text)

    if top_chunks is None:
        return [hit(doc, n, text, int(doc.get("rank", 1)), 0.0) for doc, n, text in cands]
    if not cands:
        return []
    if embed is None:
        raise ValueError("ranking PubMed chunks needs an embedder")
    texts = [c[2] for c in cands]
    from claimsqa.corpora.indexes import BM25Index, Bm25sIndex, have_bm25s
    bm25 = (Bm25sIndex if have_bm25s() else BM25Index).build(texts)
    bm = [r for r, _ in bm25.search(query, pool)]
    vecs = np.asarray(embed(texts), dtype=np.float32)
    qv = np.asarray(embed([query_instruction + query])[0], dtype=np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    qv /= max(float(np.linalg.norm(qv)), 1e-12)
    sims = vecs @ qv
    dense = sorted(range(len(texts)), key=lambda i: (-float(sims[i]), i))[:pool]
    fused = rrf([bm, dense], rrf_k)[:top_chunks]
    return [hit(*cands[r], rank=i, score=float(s), fused=i)
            for i, (r, s) in enumerate(fused, start=1)]


class Retriever:
    def __init__(self, config: ExperimentConfig, data_dir: str | Path, store: PubMedStore,
                 cache: Cache, embed: Callable[[list[str]], np.ndarray] | None = None,
                 client_factory: Callable[[], PubMedClient] | None = None):
        self.config = config
        self.root = Path(data_dir) / "corpora"
        self.store = store
        self.cache = cache
        self.embed = embed
        self.client_factory = client_factory
        self._sources: dict[str, BM25Source] = {}
        self._client: PubMedClient | None = None
        self._lock = threading.RLock()  # lazy loading, when questions run in parallel

    def source(self, name: str) -> BM25Source:
        with self._lock:
            if name not in self._sources:
                cls = HybridSource if name in DENSE_SOURCES else BM25Source
                self._sources[name] = cls(name, self.root)
            return self._sources[name]

    def corpus_hashes(self, level: str) -> dict:
        if not hasattr(self, "_manifest"):
            from claimsqa.corpora.indexes import read_manifest
            self._manifest = read_manifest(self.root)
        return {s: self._manifest.get(s, {}).get("content_hash") for s in sources_for(level)
                if s != "pubmed"}

    def pubmed(self, qid: str, ordering: int, pq: PreparedQuery) -> tuple[list[RetrievedChunk], str]:
        stored = self.store.get_pubmed(qid, ordering)
        expected = chunking_hash(self.config.chunking)
        if stored is not None and stored.get("status") == "ok" and stored.get("chunking") != expected:
            log.warning("%s/%d: stored PubMed chunks were made with other chunking settings; "
                        "fetching again", qid, ordering)
            stored = None
        if stored is not None:
            if stored.get("query_hash") != pq.query_hash:
                log.warning("%s/%d: stored PubMed results were fetched for a different query "
                            "hash", qid, ordering)
            if stored.get("status") == "ok":
                return self.select_pubmed(stored, pq), "cached"
        if self.config.pubmed.offline_only or self.client_factory is None:
            return [], "failed"
        with self._lock:
            if self._client is None:
                self._client = self.client_factory()
        try:
            result = self._client.fetch(pq.query_text, self.config.pubmed.articles)
        except PubMedError as e:
            log.warning("%s/%d: PubMed retrieval failed: %s", qid, ordering, e)
            return [], "failed"
        self.store.put_pubmed(qid, ordering, pq.query_hash, result)
        return self.select_pubmed(result, pq), "ok"

    def select_pubmed(self, stored: dict, pq: PreparedQuery) -> list[RetrievedChunk]:
        pc, rc = self.config.pubmed, self.config.retrieval
        return pubmed_hits(stored, pc.articles, pc.top_chunks, pq.query_text, self.embed,
                           rc.dense_query_instruction, rc.candidate_pool or 20, rc.rrf_k)

    def retrieve(self, qid: str, ordering: int, pq: PreparedQuery, level: str) -> RetrievalResult:
        rc = self.config.retrieval
        key = make_key("retrieval", pq.query_hash, level, rc.model_dump(), qid, ordering,
                       chunking_hash(self.config.chunking), self.corpus_hashes(level),
                       {"articles": self.config.pubmed.articles,
                        "top_chunks": self.config.pubmed.top_chunks})
        got = self.cache.get(key)
        if got is not None:
            return RetrievalResult.model_validate(got[0])
        hits: list[RetrievedChunk] = []
        status = "not_in_level"
        for src in sources_for(level):
            if src == "pubmed":
                ph, status = self.pubmed(qid, ordering, pq)
                hits.extend(ph)
                continue
            hits.extend(self.source(src).search(
                pq.query_text, per_source_k=rc.per_source_k, pool=rc.candidate_pool,
                chunks_per_doc=rc.chunks_per_doc, embed=self.embed, rrf_k=rc.rrf_k,
                unit=rc.unit, query_instruction=rc.dense_query_instruction))
        result = RetrievalResult(query_hash=pq.query_hash, corpus_level=level,  # type: ignore[arg-type]
                                 hits=hits, pubmed_status=status)  # type: ignore[arg-type]
        if status != "failed":
            self.cache.put(key, "retrieval", result.model_dump(mode="json"))
        return result
