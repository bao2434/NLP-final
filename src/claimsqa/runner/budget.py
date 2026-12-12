"""Session-safe stopping: time budget and unit budget checked between units (exit code 3)."""

from __future__ import annotations

import os
import time

# Kaggle stops a session at 12 h; questions already started (several with --parallel) still have
# to finish and the output has to be saved after the budget runs out.
KAGGLE_DEFAULT_MINUTES = 675.0


def default_budget() -> float | None:
    return KAGGLE_DEFAULT_MINUTES if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else None


class Budget:
    def __init__(self, minutes: float | None = None, max_units: int | None = None):
        self.minutes = minutes
        self.max_units = max_units
        self.start = time.monotonic()
        self.units = 0
        self.started = 0  # units begun (parallel runs start several before any finishes)

    def begin(self) -> None:
        self.started += 1

    def tick(self) -> None:
        self.units += 1

    def exhausted(self) -> bool:
        if self.max_units is not None and max(self.units, self.started) >= self.max_units:
            return True
        if self.minutes is not None and (time.monotonic() - self.start) / 60.0 >= self.minutes:
            return True
        return False

    def reason(self) -> str:
        if self.max_units is not None and max(self.units, self.started) >= self.max_units:
            return f"--max-units {self.max_units} reached"
        return f"--time-budget {self.minutes} min reached"
