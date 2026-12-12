"""Index building and loading (research R6).

Per source directory `{data_dir}/corpora/{source}/`:
  chunks.jsonl    one chunk per line (line number = row = position in the indexes)
  chunks.offsets.npy  byte offset of each line, for random access
  bm25.npz        BM25 term-weight matrix (CSC, chunks x vocab) + bm25_vocab.json
  dense.npy       float16 normalized bge-large embeddings (textbooks, statpearls)
  meta.json       counts, chunking params, content hash
`{data_dir}/corpora/corpus_manifest.json` collects every source's meta (content-hashed, versioned).
BM25 uses bm25s with English stopwords and stemming (the backend of LlamaIndex's BM25Retriever,
paper App. A.1) and dense search uses FAISS IndexFlatIP. When those packages are missing (CPU
tests), equivalent built-in implementations are used; meta.json records which backend built the
index so it is always loaded with the same one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy import sparse

from claimsqa.corpora.chunking import Chunker

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset("""a an and are as at be but by for from has have in is it its of on or
that the their there these this to was were which with not no can may will would should""".split())


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


# ------------------------------------------------------------------------------- chunk store

class ChunkStore:
    """Chunks as plain JSONL. Row r is line r; `chunks.offsets.npy` gives each line's byte offset
    so retrieval can read a handful of chunks without loading the file."""

    FIELDS = ("row", "chunk_id", "doc_id", "source", "title", "text", "start", "end", "n_tokens")

    def __init__(self, path: Path, readonly: bool = True):
        self.path = Path(path)
        self.offsets_path = self.path.with_suffix(".offsets.npy")
        self.readonly = readonly
        self._offsets: list[int] = []
        self._fh = None
        if readonly:
            if not self.path.exists():
                raise FileNotFoundError(self.path)
            self.offsets = np.load(self.offsets_path, mmap_mode="r")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "wb")

    def add_many(self, rows: list[tuple]) -> None:
        assert self._fh is not None, "chunk store opened read-only"
        for r in rows:
            self._offsets.append(self._fh.tell())
            obj = dict(zip(self.FIELDS, r))
            self._fh.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))

    def finish(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            np.save(self.offsets_path, np.asarray(self._offsets, dtype=np.int64))
            self.offsets = np.load(self.offsets_path, mmap_mode="r")

    def count(self) -> int:
        return len(self._offsets) if self._fh is not None else int(self.offsets.shape[0])

    def get_rows(self, rows: list[int]) -> list[dict]:
        out = []
        with open(self.path, "rb") as f:
            for r in rows:
                if 0 <= r < self.offsets.shape[0]:
                    f.seek(int(self.offsets[r]))
                    out.append(json.loads(f.readline().decode("utf-8")))
        return out

    def iter_texts(self, batch: int = 10000) -> Iterable[list[tuple[int, str]]]:
        part: list[tuple[int, str]] = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                part.append((obj["row"], obj["text"]))
                if len(part) >= batch:
                    yield part
                    part = []
        if part:
            yield part


# ------------------------------------------------------------------------------------- BM25

class BM25Index:
    def __init__(self, matrix: sparse.csc_matrix, vocab: dict[str, int]):
        self.matrix = matrix  # chunks x vocab, BM25 weights
        self.vocab = vocab

    @classmethod
    def build(cls, texts: Iterable[str], k1: float = 1.5, b: float = 0.75) -> BM25Index:
        vocab: dict[str, int] = {}
        rows, cols, tfs, lens = [], [], [], []
        for r, text in enumerate(texts):
            toks = bm25_tokens(text)
            lens.append(len(toks))
            for t, c in Counter(toks).items():
                j = vocab.setdefault(t, len(vocab))
                rows.append(r)
                cols.append(j)
                tfs.append(c)
        n = len(lens)
        if n == 0:
            return cls(sparse.csc_matrix((0, 0), dtype=np.float32), {})
        rows_a = np.asarray(rows, dtype=np.int64)
        cols_a = np.asarray(cols, dtype=np.int64)
        tf = np.asarray(tfs, dtype=np.float32)
        dl = np.asarray(lens, dtype=np.float32)
        avgdl = float(dl.mean()) or 1.0
        df = np.bincount(cols_a, minlength=len(vocab)).astype(np.float32)
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        w = idf[cols_a] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows_a] / avgdl))
        m = sparse.csc_matrix((w.astype(np.float32), (rows_a, cols_a)), shape=(n, len(vocab)))
        return cls(m, vocab)

    def search(self, query: str, top_n: int) -> list[tuple[int, float]]:
        ids = [self.vocab[t] for t in bm25_tokens(query) if t in self.vocab]
        if not ids or self.matrix.shape[0] == 0:
            return []
        counts = Counter(ids)
        cols = list(counts)
        sub = self.matrix[:, cols]
        weights = np.asarray([counts[c] for c in cols], dtype=np.float32)
        scores = np.asarray(sub @ weights).ravel()
        nz = np.nonzero(scores)[0]
        if nz.size == 0:
            return []
        top = nz[np.lexsort((nz, -scores[nz]))][:top_n]  # score desc, then row asc (determinism)
        return [(int(i), float(scores[i])) for i in top]

    def save(self, d: Path) -> None:
        sparse.save_npz(d / "bm25.npz", self.matrix)
        (d / "bm25_vocab.json").write_text(json.dumps(self.vocab), encoding="utf-8")

    @classmethod
    def load(cls, d: Path) -> BM25Index:
        m = sparse.load_npz(d / "bm25.npz").tocsc()
        vocab = json.loads((d / "bm25_vocab.json").read_text(encoding="utf-8"))
        return cls(m, vocab)


# ------------------------------------------------------------------------------------ dense

class DenseIndex:
    """Exact inner-product search over normalized float16 embeddings (= FAISS IndexFlatIP)."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors

    def search(self, qvec: np.ndarray, top_n: int, block: int = 65536) -> list[tuple[int, float]]:
        q = np.asarray(qvec, dtype=np.float32).ravel()
        best_i: list[np.ndarray] = []
        best_s: list[np.ndarray] = []
        for start in range(0, self.vectors.shape[0], block):
            s = np.asarray(self.vectors[start:start + block], dtype=np.float32) @ q
            k = min(top_n, s.shape[0])
            idx = np.argpartition(-s, k - 1)[:k] if k < s.shape[0] else np.arange(s.shape[0])
            best_i.append(idx + start)
            best_s.append(s[idx])
        if not best_i:
            return []
        ids = np.concatenate(best_i)
        sc = np.concatenate(best_s)
        order = np.lexsort((ids, -sc))[:top_n]
        return [(int(ids[i]), float(sc[i])) for i in order]

    @classmethod
    def load(cls, d: Path) -> DenseIndex:
        return cls(np.load(d / "dense.npy", mmap_mode="r"))


# ------------------------------------------------------------------------- library backends

def have_bm25s() -> bool:
    try:
        import bm25s  # noqa: F401
        import Stemmer  # noqa: F401
        return True
    except ImportError:
        return False


def have_faiss() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except ImportError:
        return False


class Bm25sIndex:
    """bm25s (lucene BM25, k1=1.5, b=0.75) with English stopwords + Snowball stemmer, as in
    LlamaIndex's BM25Retriever."""

    def __init__(self, retriever, n_docs: int):
        import Stemmer
        self.retriever = retriever
        self.n_docs = n_docs
        self.stemmer = Stemmer.Stemmer("english")

    @classmethod
    def build(cls, texts: Iterable[str]) -> Bm25sIndex:
        import bm25s
        import Stemmer
        texts = list(texts)
        tokens = bm25s.tokenize(texts, stopwords="en", stemmer=Stemmer.Stemmer("english"),
                                show_progress=False)
        r = bm25s.BM25()
        r.index(tokens, show_progress=False)
        return cls(r, len(texts))

    def search(self, query: str, top_n: int) -> list[tuple[int, float]]:
        import bm25s
        if self.n_docs == 0:
            return []
        q = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, show_progress=False)
        if not q.vocab:
            return []
        docs, scores = self.retriever.retrieve(q, k=min(top_n, self.n_docs), show_progress=False)
        return [(int(d), float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]

    def save(self, d: Path) -> None:
        self.retriever.save(str(d / "bm25s"))
        (d / "bm25s_n.json").write_text(json.dumps({"n_docs": self.n_docs}), encoding="utf-8")

    @classmethod
    def load(cls, d: Path) -> Bm25sIndex:
        import bm25s
        r = bm25s.BM25.load(str(d / "bm25s"), mmap=True)
        n = json.loads((d / "bm25s_n.json").read_text(encoding="utf-8"))["n_docs"]
        return cls(r, n)


class FaissIndex:
    def __init__(self, index):
        self.index = index

    def search(self, qvec: np.ndarray, top_n: int, **_: object) -> list[tuple[int, float]]:
        q = np.asarray(qvec, dtype=np.float32).reshape(1, -1)
        k = min(top_n, self.index.ntotal)
        if k == 0:
            return []
        scores, ids = self.index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    @classmethod
    def load(cls, d: Path) -> FaissIndex:
        import faiss
        return cls(faiss.read_index(str(d / "dense.faiss"), faiss.IO_FLAG_MMAP))


def load_bm25(d: Path, meta: dict):
    return Bm25sIndex.load(d) if meta.get("bm25_backend") == "bm25s" else BM25Index.load(d)


def load_dense(d: Path, meta: dict):
    return FaissIndex.load(d) if meta.get("dense_backend") == "faiss" else DenseIndex.load(d)


def read_meta(d: Path) -> dict:
    p = d / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# ------------------------------------------------------------------------------------ build

def build_source(source: str, docs: Iterable[tuple[str, str, str]], out_root: Path,
                 embed: Callable[[list[str]], np.ndarray] | None = None, dense: bool = False,
                 chunker: Chunker | None = None, method: str | None = None,
                 batch: int = 256) -> dict:
    """Chunk documents and build BM25 (+ dense) indexes for one source. Resumable per source."""
    from claimsqa.corpora.levels import CHUNKING_METHOD
    chunker = chunker or Chunker()
    method = method or CHUNKING_METHOD.get(source, "sentence")
    count = chunker.count
    d = out_root / source
    meta_path = d / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("complete"):
            log.info("%s already built (%d chunks); skipping", source, meta["n_chunks"])
            return meta
    d.mkdir(parents=True, exist_ok=True)
    store = ChunkStore(d / "chunks.jsonl", readonly=False)
    h = hashlib.sha256()
    row = 0
    n_docs = 0
    pending: list[tuple] = []
    for doc_id, title, text in docs:
        n_docs += 1
        for n, (ctext, (s, e)) in enumerate(chunker.chunk(text, method)):
            cid = f"{source}:{doc_id}:{n}"
            pending.append((row, cid, doc_id, source, title, ctext, s, e, count(ctext)))
            h.update(cid.encode())
            h.update(ctext.encode())
            row += 1
        if len(pending) >= 5000:
            store.add_many(pending)
            pending = []
    if pending:
        store.add_many(pending)
    store.finish()
    log.info("%s: %d documents -> %d chunks", source, n_docs, row)

    texts = (t for part in store.iter_texts() for _, t in part)
    bm25_backend = "bm25s" if have_bm25s() else "builtin"
    (Bm25sIndex if bm25_backend == "bm25s" else BM25Index).build(texts).save(d)
    dense_backend = None
    if dense:
        if embed is None:
            raise ValueError(f"{source}: dense index requires an embedder")
        vecs = np.lib.format.open_memmap(d / "dense.npy.tmp", mode="w+", dtype=np.float16,
                                         shape=(row, _probe_dim(embed)))
        for part in store.iter_texts(batch):
            ids = [r for r, _ in part]
            v = embed([t for _, t in part])
            vecs[ids[0]:ids[-1] + 1] = v.astype(np.float16)
        vecs.flush()
        del vecs
        (d / "dense.npy.tmp").replace(d / "dense.npy")
        dense_backend = "numpy"
        if have_faiss():
            import faiss
            mat = np.load(d / "dense.npy", mmap_mode="r")
            index = faiss.IndexFlatIP(mat.shape[1])
            for start in range(0, mat.shape[0], 65536):
                index.add(np.asarray(mat[start:start + 65536], dtype=np.float32))
            faiss.write_index(index, str(d / "dense.faiss"))
            dense_backend = "faiss"
    meta = {"source": source, "n_docs": n_docs, "n_chunks": row, "content_hash": h.hexdigest(),
            "chunking": {"method": method, **chunker.fingerprint()},
            "dense": dense, "bm25_backend": bm25_backend, "dense_backend": dense_backend,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "complete": True}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _probe_dim(embed: Callable[[list[str]], np.ndarray]) -> int:
    return int(embed(["dimension probe"]).shape[1])


def write_manifest(out_root: Path) -> dict:
    manifest = {}
    for meta_path in sorted(out_root.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest[meta["source"]] = meta
    (out_root / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2),
                                                    encoding="utf-8")
    return manifest


def read_manifest(corpora_root: Path) -> dict:
    p = corpora_root / "corpus_manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def rrf_merge(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    from claimsqa.retrieval.rrf import rrf
    return rrf(ranked_lists, k)


def ceil_div(a: int, b: int) -> int:
    return int(math.ceil(a / b))
