"""Model registry/factory: builds generators and encoders from ModelSpecs, places them on devices
(research R18: LLM -> GPU 0, encoders -> cuda:1, or cuda:0 with one GPU), and records what was
actually loaded (resolved commit hash) for the manifest."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

from claimsqa.config.schema import ExperimentConfig, ModelSpec
from claimsqa.models.batching import BatchingGenerator
from claimsqa.models.encoders import (
    NER,
    CachedEmbedder,
    CachedNER,
    CachedReranker,
    Embedder,
    FakeEmbedder,
    FakeNER,
    FakeReranker,
    Reranker,
)
from claimsqa.models.generator import CachedGenerator, Generator
from claimsqa.models.local_models import find_local, local_info
from claimsqa.models.tokenizer import Tokenizer, WhitespaceTokenizer
from claimsqa.models.vllm_backend import ModelLoadError
from claimsqa.runner.cache import Cache

log = logging.getLogger(__name__)


def gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return 0


def encoder_device(spec: ModelSpec) -> str:
    n = gpu_count()
    if n == 0:
        return "cpu"
    if n == 1:
        return "cuda:0"
    return spec.device or "cuda:1"


def resolve_revision(spec: ModelSpec) -> str | None:
    """Commit hash actually loaded: from a local snapshot path, the HF cache, or the Hub."""
    if spec.backend == "fake":
        return "fake"
    if spec.local_path:
        info = local_info(spec.local_path)
        if info and info.get("revision"):
            return info["revision"]
        m = re.search(r"snapshots[\\/]+([0-9a-f]{40})", spec.local_path)
        return m.group(1) if m else f"local:{Path(spec.local_path).name}"
    if spec.kind == "ner":
        try:
            import importlib.metadata as md
            return f"package:{md.version(spec.repo)}"
        except Exception:
            return None
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(spec.repo, revision=spec.revision, local_files_only=True)
        m = re.search(r"snapshots[\\/]+([0-9a-f]{40})", path)
        if m:
            return m.group(1)
    except Exception:
        pass
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(spec.repo, revision=spec.revision).sha
    except Exception:
        return spec.revision


class ModelHub:
    """Lazily loads models; one generative LLM in GPU memory at a time."""

    def __init__(self, config: ExperimentConfig, cache: Cache, fake_rules: str | None = None):
        self.config = config
        self.cache = cache
        self.fake_rules = fake_rules
        self._llms: dict[str, CachedGenerator] = {}
        self._embedder: Embedder | None = None
        self._reranker: Reranker | None = None
        self._ner: NER | None = None
        self._tokenizer: Tokenizer | None = None
        self.loaded: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()  # lazy loading from several worker threads
        self.workers = 1                # questions in flight (--parallel)

    def set_workers(self, n: int) -> None:
        """Questions processed at once. With more than one, each LLM's calls from the worker
        threads are merged into shared backend calls (models/batching.py)."""
        with self._lock:
            self.workers = max(1, n)
            for gen in self._llms.values():
                if isinstance(gen.inner, BatchingGenerator):
                    gen.inner.set_workers(self.workers)

    def _record(self, name: str, spec: ModelSpec, device: str | None) -> None:
        self.loaded[name] = {"kind": spec.kind, "backend": spec.backend, "repo": spec.repo,
                             "revision": resolve_revision(spec), "precision": spec.precision,
                             "quantization": spec.precision if spec.precision.endswith("4") else None,
                             "device": device,
                             "source": "local" if spec.local_path else "hub",
                             "local_path": spec.local_path}

    def spec_for(self, name: str) -> ModelSpec:
        """The registry spec, pointed at a local copy (attached dataset) when one exists."""
        spec = self.config.model_registry[name]
        if spec.backend != "fake" and spec.kind != "ner" and not spec.local_path:
            path = find_local(name)
            if path is not None:
                spec = spec.model_copy(update={"local_path": str(path)})
        return spec

    def llm(self, name: str) -> CachedGenerator:
        got = self._llms.get(name)
        if got is not None:
            return got
        with self._lock:
            if name in self._llms:
                return self._llms[name]
            return self._load_llm(name)

    def _load_llm(self, name: str) -> CachedGenerator:
        for other in list(self._llms):  # keep one LLM in GPU memory
            if self.config.model_registry[other].backend != "fake":
                self.close_llm(other)
        spec = self.spec_for(name)
        if spec.backend == "fake":
            from claimsqa.models.fake import FakeGenerator
            inner: Generator = FakeGenerator(name=name, rules_path=self.fake_rules)
        elif spec.backend == "vllm":
            from claimsqa.models.vllm_backend import VLLMGenerator
            inner = VLLMGenerator(name, spec, seed=self.config.seed)
        elif spec.backend == "hf":
            from claimsqa.models.hf_backend import HFGenerator
            inner = HFGenerator(name, spec, seed=self.config.seed)
        else:  # pragma: no cover
            raise ModelLoadError(f"unknown backend {spec.backend}")
        self._record(name, spec, spec.device)
        inner.fingerprint = {**inner.fingerprint, "name": name,
                             "revision": self.loaded[name]["revision"]}
        batched = BatchingGenerator(inner)
        batched.set_workers(self.workers)
        gen = CachedGenerator(batched, self.cache)
        self._llms[name] = gen
        return gen

    def close_llm(self, name: str) -> None:
        gen = self._llms.pop(name, None)
        if gen is not None:
            gen.close()

    def close_all(self) -> None:
        for n in list(self._llms):
            self.close_llm(n)

    def embedder(self) -> Embedder:
        if self._embedder is not None:
            return self._embedder
        with self._lock:
            return self._load_embedder()

    def _load_embedder(self) -> Embedder:
        if self._embedder is None:
            name = self.config.models.embedder
            spec = self.spec_for(name)
            if spec.backend == "fake":
                inner: Embedder = FakeEmbedder()
                dev = "cpu"
            else:
                from claimsqa.models.encoders import STEmbedder
                dev = encoder_device(spec)
                try:
                    inner = STEmbedder(name, spec, dev)
                except Exception as e:  # pragma: no cover
                    raise ModelLoadError(f"could not load embedder {name!r}: {e}") from e
            self._record(name, spec, dev)
            inner.fingerprint = {**inner.fingerprint, "revision": self.loaded[name]["revision"]}
            # vectors stay in memory only: on disk they would dwarf every other file, and
            # re-embedding after a restart is cheap compared with LLM calls
            self._embedder = CachedEmbedder(inner, Cache(None))
        return self._embedder

    def reranker(self) -> Reranker:
        if self._reranker is not None:
            return self._reranker
        with self._lock:
            return self._load_reranker()

    def _load_reranker(self) -> Reranker:
        if self._reranker is None:
            name = self.config.models.reranker
            spec = self.spec_for(name)
            if spec.backend == "fake":
                inner: Reranker = FakeReranker()
                dev = "cpu"
            else:
                from claimsqa.models.encoders import FlagReranker
                dev = encoder_device(spec)
                try:
                    inner = FlagReranker(name, spec, dev)
                except Exception as e:  # pragma: no cover
                    raise ModelLoadError(f"could not load reranker {name!r}: {e}") from e
            self._record(name, spec, dev)
            inner.fingerprint = {**inner.fingerprint, "revision": self.loaded[name]["revision"]}
            self._reranker = CachedReranker(inner, self.cache)
        return self._reranker

    def ner(self) -> NER:
        if self._ner is not None:
            return self._ner
        with self._lock:
            return self._load_ner()

    def _load_ner(self) -> NER:
        if self._ner is None:
            name = self.config.models.ner
            spec = self.spec_for(name)
            if spec.backend == "fake":
                inner: NER = FakeNER()
                dev = "cpu"
            else:
                from claimsqa.models.encoders import SciSpacyNER
                dev = encoder_device(spec)
                try:
                    inner = SciSpacyNER(name, spec, dev)
                except Exception as e:  # pragma: no cover
                    raise ModelLoadError(f"could not load NER {name!r}: {e}") from e
            self._record(name, spec, dev)
            self._ner = CachedNER(inner, self.cache)
        return self._ner

    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is not None:
            return self._tokenizer
        with self._lock:
            return self._load_tokenizer()

    def _load_tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            spec = self.spec_for(self.config.models.pipeline_llm)
            if spec.backend == "fake":
                self._tokenizer = WhitespaceTokenizer()
            else:  # pragma: no cover
                from claimsqa.models.tokenizer import HFTokenizer
                self._tokenizer = HFTokenizer(spec.local_path or spec.repo,
                                              None if spec.local_path else spec.revision)
        return self._tokenizer
