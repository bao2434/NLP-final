"""Scoring: the only pipeline-side module (besides the loader) allowed to use GoldLabel
(constitution IV). Runs only on saved records."""

from __future__ import annotations

import json
from pathlib import Path

from claimsqa.data.datasets import load_dataset
from claimsqa.data.types import GoldLabel, Question
from claimsqa.records.schemas import PredictionRecord


def load_gold(datasets: set[str], data_dir: str | Path) -> tuple[dict[str, Question],
                                                                  dict[str, GoldLabel]]:
    questions: dict[str, Question] = {}
    gold: dict[str, GoldLabel] = {}
    for name in sorted(datasets):
        ds = load_dataset(name, data_dir)
        questions.update(ds.by_qid)
        gold.update(ds.gold)
    return questions, gold


def is_correct(rec: PredictionRecord, questions: dict[str, Question],
               gold: dict[str, GoldLabel]) -> bool:
    if rec.status != "done" or rec.parsed_option_original is None:
        return False
    q = questions[rec.qid]
    return q.options.get(rec.parsed_option_original) == gold[rec.qid].answer_text


class RunningScorer:
    """Correctness of records as they are written, for the runner's progress log only. Lives here
    so the runner never sees gold labels itself (Constitution IV)."""

    def __init__(self, datasets: dict):
        self._questions: dict[str, Question] = {}
        self._labels: dict[str, GoldLabel] = {}
        for ds in datasets.values():
            self._questions.update(ds.by_qid)
            self._labels.update(ds.gold)

    def __call__(self, rec: PredictionRecord) -> bool | None:
        if rec.qid not in self._labels:
            return None
        return is_correct(rec, self._questions, self._labels)


def score(records: list[PredictionRecord], data_dir: str | Path) -> list[dict]:
    questions, gold = load_gold({r.dataset for r in records}, data_dir)
    out = []
    for r in records:
        d = r.model_dump(mode="json")
        d["correct"] = is_correct(r, questions, gold)
        out.append(d)
    return out


def write_scored(scored: list[dict], run_dir: str | Path) -> Path:
    path = Path(run_dir) / "scored.jsonl"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for d in scored:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path
