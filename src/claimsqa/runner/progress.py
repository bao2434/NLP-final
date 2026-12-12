"""Progress lines in the log while a run is going (monitoring only).

One line per finished unit (question x ordering):

    progress 37/418 (8.9%) | medqa:0123/0 112s | avg 95s/q | ETA 9.1h | budget left 10.6h |
    acc B0 52% B1 58% P 61% (n=37)

The running accuracy is computed from the records already written, after the pipeline has
finished with the unit; gold labels never reach the pipeline. It is a rough monitor only: the
report computes the real metrics.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict

log = logging.getLogger("claimsqa.progress")


def _dur(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}min"
    return f"{seconds / 3600:.1f}h"


class Progress:
    def __init__(self, label: str, total: int, done: int, budget_minutes: float | None = None,
                 every: int = 1):
        self.label = label
        self.total = total
        self.done = done
        self.session_done = 0
        self.every = max(1, every)
        self.budget_minutes = budget_minutes
        self.start = time.monotonic()
        self.unit_secs: list[float] = []
        self.finished_at: list[float] = []
        self.correct: dict[str, int] = defaultdict(int)
        self.answered: dict[str, int] = defaultdict(int)
        log.info("%s: %d units, %d already done, %d to do%s", label, total, done, total - done,
                 f", time budget {_dur(budget_minutes * 60)}" if budget_minutes else "")

    def score(self, arm: str, correct: bool | None) -> None:
        if correct is None:
            return
        self.answered[arm] += 1
        self.correct[arm] += int(correct)

    def accuracy(self) -> str:
        if not self.answered:
            return ""
        parts = [f"{a} {100 * self.correct[a] / n:.0f}%" for a, n in self.answered.items() if n]
        return "acc " + " ".join(parts) + f" (n={max(self.answered.values())})"

    def unit_done(self, name: str, seconds: float, detail: str = "") -> None:
        self.done += 1
        self.session_done += 1
        self.unit_secs.append(seconds)
        now = time.monotonic()
        self.finished_at.append(now)
        if self.session_done % self.every and self.done < self.total:
            return
        elapsed = now - self.start
        # avg = time between finished units, so it stays right when several run at once
        # (--parallel); the first unit of a session also loads the models and is left out
        if len(self.finished_at) > 1:
            avg = (self.finished_at[-1] - self.finished_at[0]) / (len(self.finished_at) - 1)
        else:
            avg = seconds
        left = self.total - self.done
        parts = [f"progress {self.done}/{self.total} ({100 * self.done / max(1, self.total):.1f}%)",
                 f"{name} {_dur(seconds)}", f"avg {_dur(avg)}/unit",
                 f"ETA {_dur(avg * left)}" if left else "all done"]
        if self.budget_minutes:
            budget_left = self.budget_minutes * 60 - elapsed
            parts.append(f"budget left {_dur(max(0.0, budget_left))}")
            if left and avg * left > budget_left:
                parts.append(f"~{int(budget_left // avg)} more this session")
        acc = self.accuracy()
        if acc:
            parts.append(acc)
        if detail:
            parts.append(detail)
        log.info("%s | %s", self.label, " | ".join(parts))
