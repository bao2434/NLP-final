"""Work units = (question, ordering). Default schedule = ordering rounds: ordering 0 for every
item first, then ordering 1, ... (FR-034), so single-order results exist early."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkUnit:
    qid: str
    dataset: str
    ordering_index: int
    item: int = 0  # plan item index (0 for config runs)


def make_units(qids_per_item: list[list[tuple[str, str]]], orderings: int,
               schedule: str = "ordering_rounds") -> list[WorkUnit]:
    """`qids_per_item`: for each item (in plan order) a list of (qid, dataset) in file order."""
    units: list[WorkUnit] = []
    if schedule == "ordering_rounds":
        for o in range(orderings):
            for i, items in enumerate(qids_per_item):
                units += [WorkUnit(q, d, o, i) for q, d in items]
    else:
        for i, items in enumerate(qids_per_item):
            for q, d in items:
                units += [WorkUnit(q, d, o, i) for o in range(orderings)]
    return units
