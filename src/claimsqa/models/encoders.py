"""Embedder (bge-large-en-v1.5), reranker (bge-reranker-v2-gemma), NER (SciSpaCy), their fake
CPU stand-ins, and cache wrappers (all embedding/scoring calls go through the cache)."""

from __future__ import annotations

import base64
import hashlib
import re
import threading
import time

import numpy as np

from claimsqa.config.schema import ModelSpec
from claimsqa.runner.cache import Cache, make_key
from claimsqa.runner.timing import charge_cached, waiting_lock

_TOK = re.compile(r"[a-z0-9]+")

# The encoders share one GPU (cuda:1): when questions run in parallel, their calls take turns.
_ENCODER_LOCK = threading.Lock()


def _encode_vec(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v, dtype=np.float16).tobytes()).decode("ascii")


def _decode_vec(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32)


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


# ---------------------------------------------------------------- interfaces + real backends

class Embedder:
    name = "embedder"
    fingerprint: dict = {}

    def embed(self, texts: list[str]) -> np.ndarray:  # normalized rows
        raise NotImplementedError


class Reranker:
    name = "reranker"
    fingerprint: dict = {}

    def score(self, query: str, passages: list[str]) -> list[float]:
        raise NotImplementedError


class NER:
    name = "ner"
    fingerprint: dict = {}

    def entities(self, text: str) -> list[str]:
        raise NotImplementedError


class STEmbedder(Embedder):  # pragma: no cover - GPU
    def __init__(self, name: str, spec: ModelSpec, device: str):
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.spec = spec
        self.model = SentenceTransformer(spec.local_path or spec.repo, device=device,
                                         revision=None if spec.local_path else spec.revision)
        if spec.precision == "fp16" and device.startswith("cuda"):
            self.model = self.model.half()
        self.fingerprint = {"repo": spec.repo, "precision": spec.precision}

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        v = self.model.encode(texts, batch_size=self.spec.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


class FlagReranker(Reranker):  # pragma: no cover - GPU
    def __init__(self, name: str, spec: ModelSpec, device: str):
        from FlagEmbedding import FlagLLMReranker
        self.name = name
        self.spec = spec
        try:
            self.model = FlagLLMReranker(spec.local_path or spec.repo, use_fp16=True,
                                         devices=[device])
        except TypeError:
            self.model = FlagLLMReranker(spec.local_path or spec.repo, use_fp16=True)
        self.fingerprint = {"repo": spec.repo, "precision": spec.precision}

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        s = self.model.compute_score([[query, p] for p in passages],
                                     batch_size=self.spec.batch_size)
        if isinstance(s, (int, float)):
            s = [s]
        return [float(x) for x in s]


class SciSpacyNER(NER):  # pragma: no cover - GPU
    def __init__(self, name: str, spec: ModelSpec, device: str):
        import spacy
        if device.startswith("cuda"):
            try:
                spacy.require_gpu(int(device.split(":")[1]) if ":" in device else 0)
            except Exception:
                pass
        self.name = name
        self.nlp = spacy.load(spec.local_path or spec.repo)
        self.fingerprint = {"repo": spec.repo}

    def entities(self, text: str) -> list[str]:
        return [e.text for e in self.nlp(text).ents]


# ---------------------------------------------------------------- fakes (CPU tests)

class FakeEmbedder(Embedder):
    """Hashing bag-of-words vectors: deterministic; texts sharing words are similar."""

    def __init__(self, dim: int = 256):
        self.name = "fake-embedder"
        self.dim = dim
        self.fingerprint = {"backend": "fake", "dim": dim}

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in _TOK.findall(t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                m[i, h % self.dim] += 1.0
        return _normalize(m)


class FakeReranker(Reranker):
    def __init__(self):
        self.name = "fake-reranker"
        self.fingerprint = {"backend": "fake"}

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(_TOK.findall(query.lower()))
        out = []
        for p in passages:
            w = _TOK.findall(p.lower())
            out.append(len(q & set(w)) / (1.0 + len(set(w))) if w else 0.0)
        return out


class FakeNER(NER):
    def __init__(self):
        self.name = "fake-ner"
        self.fingerprint = {"backend": "fake"}

    def entities(self, text: str) -> list[str]:
        words = re.findall(r"[A-Za-z][A-Za-z0-9\-]+", text)
        caps = [w for w in words if w[0].isupper()]
        return caps or [w for w in words if len(w) > 3]


# ---------------------------------------------------------------- cache wrappers

class CachedEmbedder(Embedder):
    def __init__(self, inner: Embedder, cache: Cache):
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.fingerprint = inner.fingerprint

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        keys = [make_key("emb", self.fingerprint, t) for t in texts]
        vecs: list[np.ndarray | None] = [None] * len(texts)
        miss: dict[str, list[int]] = {}
        for i, k in enumerate(keys):
            got = self.cache.get(k)
            if got is None:
                miss.setdefault(k, []).append(i)
            else:
                vecs[i] = _decode_vec(got[0])
                charge_cached(got[1])
        if miss:
            first = [idx[0] for idx in miss.values()]
            t0 = time.perf_counter()
            with waiting_lock(_ENCODER_LOCK, "encoder_lock"):
                m = self.inner.embed([texts[i] for i in first])
            per = (time.perf_counter() - t0) / len(first)
            for (k, idxs), row in zip(miss.items(), m):
                enc = _encode_vec(row)
                self.cache.put(k, "emb", enc, per)
                dec = _decode_vec(enc)  # identical precision for hits and misses
                for i in idxs:
                    vecs[i] = dec
        return _normalize(np.vstack(vecs).astype(np.float32))


class CachedReranker(Reranker):
    def __init__(self, inner: Reranker, cache: Cache):
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.fingerprint = inner.fingerprint

    def score(self, query: str, passages: list[str]) -> list[float]:
        keys = [make_key("rerank", self.fingerprint, query, p) for p in passages]
        out: list[float | None] = [None] * len(passages)
        miss: dict[str, list[int]] = {}
        for i, k in enumerate(keys):
            got = self.cache.get(k)
            if got is None:
                miss.setdefault(k, []).append(i)
            else:
                out[i] = float(got[0])
                charge_cached(got[1])
        if miss:
            first = [idx[0] for idx in miss.values()]
            t0 = time.perf_counter()
            with waiting_lock(_ENCODER_LOCK, "encoder_lock"):
                scores = self.inner.score(query, [passages[i] for i in first])
            per = (time.perf_counter() - t0) / len(first)
            for (k, idxs), s in zip(miss.items(), scores):
                self.cache.put(k, "rerank", float(s), per)
                for i in idxs:
                    out[i] = float(s)
        return [float(x) for x in out]  # type: ignore[arg-type]


class CachedNER(NER):
    def __init__(self, inner: NER, cache: Cache):
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.fingerprint = inner.fingerprint

    def entities(self, text: str) -> list[str]:
        val, hit, secs = self.cache.get_or_compute("ner", [self.fingerprint, text],
                                                   lambda: self._entities(text))
        if hit:
            charge_cached(secs)
        return list(val)

    def _entities(self, text: str) -> list[str]:
        with waiting_lock(_ENCODER_LOCK, "encoder_lock"):
            return self.inner.entities(text)
