"""Stage timer. Reported latency uses each stage's ORIGINAL compute time, also for cache hits
(research R16): cached components charge the stored compute seconds to the current stage.

Waiting is not compute: time spent queueing for a shared LLM batch or for a lock held by another
question's thread is taken out of the current stage (`exclude_wait`) and kept apart in
`Timer.waited`. A stage can report its completion to `Timer.on_stage` (monitoring log)."""

from __future__ import annotations

import contextvars
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Callable, Iterator

_current: contextvars.ContextVar[Timer | None] = contextvars.ContextVar("claimsqa_timer",
                                                                         default=None)


class Timer:
    def __init__(self) -> None:
        self.stages: dict[str, float] = defaultdict(float)
        self.cache_hits: set[str] = set()
        self.waited: dict[str, float] = defaultdict(float)
        self._stack: list[str] = []
        # called as on_stage(stage, own_seconds) when a stage ends (not for the outermost one)
        self.on_stage: Callable[[str, float], None] | None = None

    @contextmanager
    def __call__(self, stage: str) -> Iterator[None]:
        token = _current.set(self)
        self._stack.append(stage)
        before = self.stages[stage]
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self._stack.pop()
            self.stages[stage] += dt
            if self._stack:
                # nested: count only in the innermost stage; parent gets the remainder
                self.stages[self._stack[-1]] -= dt
                if self.on_stage is not None:
                    try:
                        self.on_stage(stage, self.stages[stage] - before)
                    except Exception:  # monitoring must never break a run
                        pass
            _current.reset(token)

    @property
    def current_stage(self) -> str:
        return self._stack[-1] if self._stack else "other"

    def charge(self, seconds: float, cached: bool) -> None:
        """Add original compute seconds of a cache hit to the current stage."""
        if cached:
            self.stages[self.current_stage] += seconds
            self.cache_hits.add(self.current_stage)

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 6) for k, v in self.stages.items()}


def current_timer() -> Timer | None:
    return _current.get()


def exclude_wait(seconds: float, what: str = "wait") -> None:
    """Take time spent waiting (not computing) out of the current stage."""
    t = _current.get()
    if t is not None and seconds > 0:
        t.stages[t.current_stage] -= seconds
        t.waited[what] += seconds


@contextmanager
def waiting_lock(lock, what: str = "lock") -> Iterator[None]:
    """Acquire `lock`; the time spent waiting for it is excluded from the current stage."""
    t0 = time.perf_counter()
    with lock:
        exclude_wait(time.perf_counter() - t0, what)
        yield


def charge_cached(seconds: float) -> None:
    t = _current.get()
    if t is not None:
        t.charge(seconds, cached=True)


@contextmanager
def activate(timer: Timer, stage: str = "other") -> Iterator[Timer]:
    with timer(stage):
        yield timer
