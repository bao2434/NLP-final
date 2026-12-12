"""Content-addressed cache stored as plain JSONL files (research R9).

Layout: `{cache_dir}/{stage}.jsonl` (e.g. gen.jsonl, rerank.jsonl, root_summary.jsonl,
retrieval.jsonl), one line per entry:
    {"key": "<sha256>", "stage": "gen", "seconds": 1.23, "value": ...}
key = SHA-256 of the canonical JSON of the key parts (stage, prompt, model + revision, settings,
input). All files are loaded into memory when the cache opens; new entries are appended.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from claimsqa.records.jsonl import JsonlLog


def make_key(*parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _key(obj: dict) -> str:
    return obj["key"]


_namespace: contextvars.ContextVar[tuple[str, bool]] = contextvars.ContextVar(
    "claimsqa_cache_ns", default=("", False))


@contextmanager
def namespace(ns: str, mirror: bool = False):
    """Within this block (this thread), every cache lookup uses keys of its own, so nothing
    computed outside the block is reused. Writes go to those keys; with `mirror` they are also
    written under the plain keys (if not there yet), so work done here can be reused outside.
    The latency experiment uses it to measure each (setting, method) from scratch."""
    token = _namespace.set((ns, mirror))
    try:
        yield
    finally:
        _namespace.reset(token)


def _ns_key(key: str) -> str:
    ns = _namespace.get()[0]
    return make_key("namespace", ns, key) if ns else key


class Cache:
    """key -> JSON value; records the original compute seconds of each entry.

    `path` is a directory (None = memory only). `readonly` caches never write; `fallbacks` are
    consulted after this cache (e.g. a previous session's cache attached read-only).
    """

    def __init__(self, path: str | Path | None, readonly: bool = False,
                 fallbacks: list[Cache] | None = None):
        self.path = Path(path) if path else None
        self.readonly = readonly
        self.fallbacks = fallbacks or []
        self._lock = threading.Lock()
        self._logs: dict[str, JsonlLog] = {}
        self._index: dict[str, dict] = {}
        if self.path is not None:
            if self.path.suffix == ".sqlite":
                raise ValueError(f"{self.path}: the cache is now a directory of .jsonl files")
            if not readonly:
                self.path.mkdir(parents=True, exist_ok=True)
            if self.path.is_dir():
                for f in sorted(self.path.glob("*.jsonl")):
                    self._log(f.stem)
        self.hits = 0
        self.misses = 0

    def _log(self, stage: str) -> JsonlLog:
        if stage not in self._logs:
            file = (self.path / f"{stage}.jsonl") if self.path is not None else None
            log = JsonlLog(file, _key, readonly=self.readonly)
            self._logs[stage] = log
            self._index.update(log.index)
        return self._logs[stage]

    def get(self, key: str) -> tuple[Any, float] | None:
        return self._get(_ns_key(key))

    def _get(self, key: str) -> tuple[Any, float] | None:
        with self._lock:
            obj = self._index.get(key)
        if obj is not None:
            return obj["value"], float(obj.get("seconds") or 0.0)
        for fb in self.fallbacks:
            got = fb._get(key)
            if got is not None:
                return got
        return None

    def put(self, key: str, stage: str, value: Any, compute_seconds: float = 0.0) -> None:
        if self.readonly:
            raise PermissionError("cache opened read-only")
        obj = {"key": _ns_key(key), "stage": stage, "seconds": round(float(compute_seconds), 6),
               "value": value}
        mirror = obj["key"] != key and _namespace.get()[1]
        with self._lock:
            self._index[obj["key"]] = self._log(stage).append(obj)
            if mirror and key not in self._index:
                self._index[key] = self._log(stage).append({**obj, "key": key})

    def get_or_compute(self, stage: str, key_parts: Any,
                       fn: Callable[[], Any]) -> tuple[Any, bool, float]:
        """Return (value, cache_hit, original_compute_seconds)."""
        key = make_key(stage, key_parts)
        got = self.get(key)  # (namespace applied in get/put)
        if got is not None:
            self.hits += 1
            return got[0], True, got[1]
        self.misses += 1
        t0 = time.perf_counter()
        value = fn()
        secs = time.perf_counter() - t0
        if not self.readonly:
            self.put(key, stage, value, secs)
        return value, False, secs

    def count(self) -> int:
        with self._lock:
            return len(self._index)

    def close(self) -> None:  # files are closed after every write
        return None
