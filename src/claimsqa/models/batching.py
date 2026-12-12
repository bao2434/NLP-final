"""Merge the LLM calls of questions that run in parallel into one backend call (--parallel).

On a T4 one vLLM call takes about as long as its longest output, almost regardless of how many
prompts it carries. With several questions in flight, each worker thread's `generate` call is
queued; when every worker is waiting (or `max_wait` seconds after the backend became free) the
queued calls go to the backend together as one call, and each caller gets back exactly its own
results. The wait counts from when the backend is free, not from when a request arrived: a
request that queued during a long batch must still give that batch's callers a moment to send
their next requests, or the questions drift out of step and each batch carries only some of
them. Prompts and
generation settings are unchanged, so the method's outputs are the same as one question at a
time (up to the usual floating-point effects of batch composition).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from claimsqa.models.generator import Generator, GenParams, GenResult
from claimsqa.runner.timing import exclude_wait


@dataclass
class _Request:
    prompts: list[str]
    params: GenParams
    json_schema: dict | None
    t: float = field(default_factory=time.monotonic)
    started: float | None = None   # when the backend call carrying it began
    out: list[GenResult] | None = None
    error: BaseException | None = None
    done: bool = False


class BatchingGenerator(Generator):
    def __init__(self, inner: Generator, max_wait: float = 1.0):
        self.inner = inner
        self.name = inner.name
        self.max_wait = max_wait
        self._cv = threading.Condition()
        self._pending: list[_Request] = []
        self._busy = False
        self._workers = 1
        self._free_since = time.monotonic()  # when the backend last finished a batch
        self.calls = 0     # backend calls made
        self.merged = 0    # caller requests they carried

    @property
    def fingerprint(self) -> dict[str, Any]:  # type: ignore[override]
        return self.inner.fingerprint

    @fingerprint.setter
    def fingerprint(self, value: dict[str, Any]) -> None:
        self.inner.fingerprint = value

    def set_workers(self, n: int) -> None:
        """Number of threads that may call generate; a batch starts as soon as all wait."""
        with self._cv:
            self._workers = max(1, n)
            self._cv.notify_all()

    def _waited(self) -> float:
        return time.monotonic() - max(self._pending[0].t, self._free_since)

    def _ready(self) -> bool:
        if not self._pending or self._busy:
            return False
        return len(self._pending) >= self._workers or self._waited() >= self.max_wait

    def generate(self, prompts: list[str], params: GenParams,
                 json_schema: dict | None = None) -> list[GenResult]:
        if not prompts:
            return []
        req = _Request(list(prompts), params, json_schema)
        with self._cv:
            self._pending.append(req)
            self._cv.notify_all()
            while not req.done:
                if self._ready():
                    batch, self._pending = self._pending, []
                    self._busy = True
                    now = time.monotonic()
                    for r in batch:
                        r.started = now
                    self._cv.release()
                    try:
                        self._run(batch)
                    finally:
                        self._cv.acquire()
                        self._busy = False
                        self._free_since = time.monotonic()
                        for r in batch:
                            r.done = True
                        self._cv.notify_all()
                else:
                    left = (self.max_wait - self._waited()
                            if self._pending and not self._busy else None)
                    self._cv.wait(timeout=max(0.01, left) if left is not None else None)
        # queueing for the shared batch is waiting, not this caller's compute
        if req.started is not None:
            exclude_wait(req.started - req.t, "llm_queue")
        if req.error is not None:
            raise req.error
        return req.out or []

    def _run(self, batch: list[_Request]) -> None:
        self.calls += 1
        self.merged += len(batch)
        try:
            outs = self.inner.generate_many([(r.prompts, r.params, r.json_schema) for r in batch])
            for r, o in zip(batch, outs):
                r.out = o
        except BaseException as e:  # every caller in the batch sees the failure
            for r in batch:
                r.error = e

    def close(self) -> None:
        self.inner.close()
