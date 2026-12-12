"""Token counting/truncation with the pipeline LLM's tokenizer (whitespace stand-in for tests)."""

from __future__ import annotations

import threading

from claimsqa.runner.timing import waiting_lock


class Tokenizer:
    name = "tokenizer"

    def count(self, text: str) -> int:
        raise NotImplementedError

    def truncate(self, text: str, n: int) -> str:
        raise NotImplementedError


class WhitespaceTokenizer(Tokenizer):
    name = "whitespace"

    def count(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, n: int) -> str:
        words = text.split()
        return text if len(words) <= n else " ".join(words[:max(0, n)])


class HFTokenizer(Tokenizer):  # pragma: no cover - needs transformers + model files
    def __init__(self, repo: str, revision: str | None = None):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.name = repo
        # fast (Rust) tokenizers fail with "Already borrowed" when used from several threads
        self._lock = threading.Lock()

    def count(self, text: str) -> int:
        with waiting_lock(self._lock, "tokenizer_lock"):
            return len(self.tok.encode(text, add_special_tokens=False))

    def truncate(self, text: str, n: int) -> str:
        with waiting_lock(self._lock, "tokenizer_lock"):
            ids = self.tok.encode(text, add_special_tokens=False)
            return text if len(ids) <= n else self.tok.decode(ids[:max(0, n)])
