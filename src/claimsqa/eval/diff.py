"""Disagreements: (qid, ordering) where exactly one of two arms is correct."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def disagreements(run_dir: str | Path, arm_a: str, arm_b: str,
                  dataset: str | None = None) -> list[dict]:
    p = Path(run_dir) / "scored.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run `report` first")
    by: dict[tuple, dict[str, bool]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if dataset and d["dataset"] != dataset:
            continue
        if d["arm"] in (arm_a, arm_b):
            key = (d["qid"], d["ordering_index"], d.get("variant", ""), d["qa_model"])
            by.setdefault(key, {})[d["arm"]] = bool(d["correct"])
    out = []
    for (qid, o, v, qa), res in sorted(by.items()):
        if arm_a in res and arm_b in res and res[arm_a] != res[arm_b]:
            out.append({"qid": qid, "ordering": o, "variant": v, "qa_model": qa,
                        "correct_arm": arm_a if res[arm_a] else arm_b})
    return out


def write_csv(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "ordering", "variant", "qa_model", "correct_arm"])
        w.writeheader()
        w.writerows(rows)
