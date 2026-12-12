"""Chunking, as in the paper (App. A.1):

* Simple Wikipedia and medical textbooks: LlamaIndex SentenceSplitter, 1000-token chunks, 200 overlap.
* StatPearls: MedRAG's hierarchical chunking script (see corpora/statpearls.py); no re-splitting.
* PubMed Central full text: semantic chunking sentence by sentence, breakpoint 95th percentile
  (LlamaIndex SemanticSplitterNodeParser, buffer_size=1).
* All inputs: special characters removed, then a final SentenceSplitter pass to <= 1024 tokens.

`Chunker(cfg)` with splitter="llamaindex" calls LlamaIndex itself (tokens counted with LlamaIndex's
default tiktoken tokenizer). splitter="builtin" re-implements the same rules without the
dependency (word counts instead of tiktoken tokens); it is for CPU tests.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Callable

import numpy as np

CountFn = Callable[[str], int]
EmbedFn = Callable[[list[str]], np.ndarray]
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_SPECIAL = re.compile(r"[^\w\s.,;:!?()\[\]{}%/+\-'\"=<>&*#@°±×µ≤≥²³·]")


def word_count(text: str) -> int:
    return len(text.split())


def clean(text: str) -> str:
    """Special-character removal and whitespace normalization."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = _SPECIAL.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    parts = []
    for para in text.split("\n"):
        parts.extend(s.strip() for s in _SENT.split(para) if s.strip())
    return parts


# --- built-in equivalents ------------------------------------------------------------------------

def sentence_split(text: str, chunk_size: int = 1000, chunk_overlap: int = 200,
                   count: CountFn = word_count) -> list[str]:
    """Greedy sentence packing with sentence-level overlap (SentenceSplitter semantics)."""
    sents: list[str] = []
    for s in split_sentences(text):  # a sentence longer than a chunk is split by words
        sents.extend(_halve_until_fits(s, chunk_size, count))
    chunks: list[str] = []
    cur: list[str] = []
    cur_n = 0
    for s in sents:
        n = count(s)
        if cur and cur_n + n > chunk_size:
            chunks.append(" ".join(cur))
            keep: list[str] = []
            kn = 0
            for prev in reversed(cur):  # overlap: trailing sentences up to chunk_overlap tokens
                pn = count(prev)
                if kn + pn > chunk_overlap:
                    break
                keep.insert(0, prev)
                kn += pn
            cur, cur_n = keep, kn
            if cur and cur_n + n > chunk_size:  # overlap + sentence would not fit
                cur, cur_n = [], 0
        cur.append(s)
        cur_n += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def final_split(text: str, max_tokens: int = 1024, count: CountFn = word_count,
                overlap: int = 200) -> list[str]:
    if count(text) <= max_tokens:
        return [text]
    return [p for p in sentence_split(text, max_tokens, overlap, count) if p.strip()]


def _halve_until_fits(piece: str, max_tokens: int, count: CountFn) -> list[str]:
    words = piece.split()
    if count(piece) <= max_tokens or len(words) <= 1:
        return [piece]
    mid = len(words) // 2
    return (_halve_until_fits(" ".join(words[:mid]), max_tokens, count)
            + _halve_until_fits(" ".join(words[mid:]), max_tokens, count))


def semantic_chunk(text: str, embed: EmbedFn, breakpoint_percentile: float = 95.0,
                   buffer_size: int = 1) -> list[str]:
    """SemanticSplitterNodeParser's algorithm: embed each sentence together with `buffer_size`
    neighbours on each side, and split after sentence i when the cosine distance between groups
    i and i+1 is above the given percentile of all such distances."""
    sents = split_sentences(text)
    if len(sents) <= 1:
        return [" ".join(sents)] if sents else []
    groups = [" ".join(sents[max(0, i - buffer_size):i + 1 + buffer_size])
              for i in range(len(sents))]
    v = np.asarray(embed(groups), dtype=np.float32)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    dist = 1.0 - np.sum(v[:-1] * v[1:], axis=1)
    thr = float(np.percentile(dist, breakpoint_percentile))
    chunks, cur = [], [sents[0]]
    for i, d in enumerate(dist):
        if d > thr:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(sents[i + 1])
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# --- LlamaIndex ----------------------------------------------------------------------------------

# NLTK >= 3.10 runs every regex pass under a 5 s wall-clock limit (a guard against malicious
# patterns). LlamaIndex's SentenceSplitter uses NLTK's punkt, whose fixed patterns scan the whole
# document; a whole textbook (Harrison's: 22 M characters) legitimately takes longer. The patterns
# are NLTK's own and the text is our corpus, so the limit is raised for chunking, not removed.
NLTK_REGEX_TIMEOUT_S = 1800.0


def _relax_nltk_regex_timeout() -> None:
    try:
        from nltk import redos
    except ImportError:  # older NLTK: no limit
        return
    if redos.DEFAULT_TIMEOUT is not None and redos.DEFAULT_TIMEOUT < NLTK_REGEX_TIMEOUT_S:
        redos.DEFAULT_TIMEOUT = NLTK_REGEX_TIMEOUT_S


def _llama_embed_model(fn: EmbedFn) -> Any:  # pragma: no cover - exercised when llama_index exists
    from llama_index.core.base.embeddings.base import BaseEmbedding
    from llama_index.core.bridge.pydantic import PrivateAttr

    class _FnEmbedding(BaseEmbedding):
        _fn: Any = PrivateAttr()

        def __init__(self, f: EmbedFn, **kw: Any):
            super().__init__(model_name="claimsqa-embedder", embed_batch_size=64, **kw)
            self._fn = f

        @classmethod
        def class_name(cls) -> str:
            return "ClaimsqaEmbedding"

        def _get_text_embedding(self, text: str) -> list[float]:
            return [float(x) for x in self._fn([text])[0]]

        def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
            return [[float(x) for x in v] for v in self._fn(texts)]

        def _get_query_embedding(self, query: str) -> list[float]:
            return self._get_text_embedding(query)

        async def _aget_query_embedding(self, query: str) -> list[float]:
            return self._get_text_embedding(query)

    return _FnEmbedding(fn)


class Chunker:
    """The paper's chunking rules with one backend (see module docstring)."""

    def __init__(self, cfg: Any = None, embed: EmbedFn | None = None,
                 count: CountFn | None = None):
        from claimsqa.config.schema import ChunkingConfig
        self.cfg = cfg or ChunkingConfig(splitter="builtin")
        self.embed = embed
        self.backend = self.cfg.splitter
        if self.backend == "llamaindex":
            try:
                from llama_index.core.node_parser import SentenceSplitter
                from llama_index.core.utils import get_tokenizer
            except ImportError as e:
                raise ImportError("chunking.splitter=llamaindex needs `pip install "
                                  "llama-index-core` (or set chunking.splitter=builtin)") from e
            _relax_nltk_regex_timeout()
            tok = get_tokenizer()
            self.count: CountFn = count or (lambda t: len(tok(t)))
            self._sentence = SentenceSplitter(chunk_size=self.cfg.chunk_size,
                                              chunk_overlap=self.cfg.chunk_overlap)
            self._final = SentenceSplitter(chunk_size=self.cfg.final_max_tokens,
                                           chunk_overlap=self.cfg.final_overlap)
            self._semantic = None
        else:
            self.count = count or word_count

    def fingerprint(self) -> dict:
        fp: dict[str, Any] = {**self.cfg.model_dump(), "count": "tiktoken" if (
            self.backend == "llamaindex") else "words"}
        if self.backend == "llamaindex":  # pragma: no cover
            import llama_index.core
            fp["llama_index_core"] = llama_index.core.__version__
        return fp

    def fingerprint_hash(self) -> str:
        return chunking_hash(self.cfg)

    def sentence(self, text: str) -> list[str]:
        if self.backend == "llamaindex":  # pragma: no cover
            return [c for c in self._sentence.split_text(text) if c.strip()]
        return sentence_split(text, self.cfg.chunk_size, self.cfg.chunk_overlap, self.count)

    def final(self, text: str) -> list[str]:
        if self.backend == "llamaindex":  # pragma: no cover
            return [c for c in self._final.split_text(text) if c.strip()]
        return final_split(text, self.cfg.final_max_tokens, self.count, self.cfg.final_overlap)

    def semantic(self, text: str) -> list[str]:
        if self.embed is None:
            raise ValueError("semantic chunking needs an embedder")
        if self.backend == "llamaindex":  # pragma: no cover
            from llama_index.core import Document
            from llama_index.core.node_parser import SemanticSplitterNodeParser
            if self._semantic is None:
                self._semantic = SemanticSplitterNodeParser.from_defaults(
                    embed_model=_llama_embed_model(self.embed),
                    buffer_size=self.cfg.semantic_buffer_size,
                    breakpoint_percentile_threshold=self.cfg.semantic_breakpoint_percentile)
            nodes = self._semantic.get_nodes_from_documents([Document(text=text)])
            return [n.get_content() for n in nodes if n.get_content().strip()]
        return semantic_chunk(text, self.embed, self.cfg.semantic_breakpoint_percentile,
                              self.cfg.semantic_buffer_size)

    def chunk(self, text: str, method: str = "sentence") -> list[tuple[str, tuple[int, int]]]:
        """clean -> method ("sentence" | "semantic" | "none") -> final <=1024 split.
        Returns (chunk_text, char_span) pairs; spans index into the cleaned text."""
        text = clean(text)
        if not text:
            return []
        if method == "semantic":
            pieces = self.semantic(text)
        elif method == "none":
            pieces = [text]
        elif method == "sentence":
            pieces = self.sentence(text)
        else:
            raise ValueError(f"unknown chunking method {method!r}")
        out = []
        pos = 0
        for p in pieces:
            for f in self.final(p):
                f = f.strip()
                probe = f[:60]
                start = text.find(probe, max(0, pos - 4000))
                if start < 0:
                    start = text.find(probe)
                start = max(start, 0)
                out.append((f, (start, start + len(f))))
                pos = start + 1
        return out


def chunking_hash(cfg: Any) -> str:
    """Identifies the chunking rules (stored with fetched PubMed chunks; no imports needed)."""
    blob = json.dumps(cfg.model_dump(), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def chunk_document(text: str, method: str = "sentence", count: CountFn = word_count,
                   embed: EmbedFn | None = None, max_tokens: int = 1024,
                   chunker: Chunker | None = None) -> list[tuple[str, tuple[int, int]]]:
    if chunker is None:
        from claimsqa.config.schema import ChunkingConfig
        chunker = Chunker(ChunkingConfig(splitter="builtin", final_max_tokens=max_tokens),
                          embed=embed, count=count)
    return chunker.chunk(text, method)
