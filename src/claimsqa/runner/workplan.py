"""JSON work plans for team execution (contracts/work-plan.md)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from claimsqa.config.loader import ConfigError, load_config, load_yaml
from claimsqa.config.schema import ExperimentConfig
from claimsqa.data.datasets import load_dataset
from claimsqa.data.subsets import read_subset
from claimsqa.data.types import parse_qid
from claimsqa.runner.manifest import default_run_id


class PlanError(ValueError):
    """Invalid plan (exit code 2)."""


class PlanItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment: str
    dataset: Literal["pubmedqa", "medqa", "mmlu", "mmlu_val"]
    range: tuple[int, int] | None = None
    ids: list[str] | None = None
    subset: str | None = None

    @model_validator(mode="after")
    def _one_selector(self) -> PlanItem:
        n = sum(x is not None for x in (self.range, self.ids, self.subset))
        if n != 1:
            raise ValueError("exactly one of range, ids, subset is required per item")
        if self.range is not None and not (0 <= self.range[0] < self.range[1]):
            raise ValueError(f"range must satisfy 0 <= start < end: {self.range}")
        return self

    def selector(self) -> dict:
        if self.range is not None:
            return {"range": list(self.range)}
        if self.ids is not None:
            return {"ids": list(self.ids)}
        return {"subset": self.subset}


class WorkPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_version: Literal[1] = 1
    plan_id: str
    member: str
    description: str = ""
    base_config: str = "configs/base.yaml"
    config_overrides: dict = Field(default_factory=dict)
    schedule: Literal["ordering_rounds", "item_order"] = "ordering_rounds"
    orderings: Literal[1, 5] = 5
    required_accelerator: Literal["T4x2", "T4", "P100", "any"] = "T4x2"
    required_inputs: list[str] = Field(default_factory=list)
    items: list[PlanItem]
    estimate: dict = Field(default_factory=dict)


@dataclass
class ResolvedItem:
    index: int
    item: PlanItem
    config: ExperimentConfig
    config_hash: str
    run_id: str
    qids: list[str]

    @property
    def shard(self) -> dict:
        return {"item": self.index, "experiment": self.item.experiment,
                "dataset": self.item.dataset, **self.item.selector(), "n": len(self.qids)}


def load_plan(path: str | Path) -> WorkPlan:
    try:
        return WorkPlan.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
    except FileNotFoundError as e:
        raise PlanError(f"plan file not found: {path}") from e
    except Exception as e:
        raise PlanError(f"invalid plan {path}: {e}") from e


def find_path(p: str, plan_path: Path | None) -> Path:
    cand = Path(p)
    if cand.is_absolute() or cand.exists():
        return cand
    if plan_path is not None:
        for base in [plan_path.parent, *plan_path.parents]:
            if (base / p).exists():
                return base / p
    return cand


def ordered_qids(dataset: str, data_dir: str | Path, sample=None) -> list[str]:
    """The question IDs a run uses, in run order: the stratified sample when the config sets one
    for this dataset (data/sampling.py), else every question in source-file order; cut to the
    first `sample.take` questions when set."""
    n = sample.sizes.get(dataset) if sample is not None else None
    if n is None:
        qids = [q.qid for q in load_dataset(dataset, data_dir).questions]
    else:
        from claimsqa.data.sampling import sampled_qids
        qids = sampled_qids(dataset, data_dir, n, sample.seed)
    take = sample.take.get(dataset) if sample is not None else None
    return qids[:take] if take else qids


def select_qids(item: PlanItem, data_dir: str | Path, plan_path: Path | None = None,
                sample=None) -> list[str]:
    """A range indexes positions in the run order (the sample, if any), not source indices."""
    all_q = ordered_qids(item.dataset, data_dir, sample)
    if item.range is not None:
        start, end = item.range
        if end > len(all_q):
            raise PlanError(f"{item.dataset} range {item.range} exceeds {len(all_q)} questions")
        return all_q[start:end]
    known = set(all_q)
    ids = item.ids if item.ids is not None else read_subset(find_path(item.subset or "", plan_path))
    ids = [q for q in ids if parse_qid(q)[0] == item.dataset]
    bad = [q for q in ids if q not in known]
    if bad:
        raise PlanError(f"unknown question IDs in plan item: {bad[:5]}")
    return sorted(ids, key=lambda q: parse_qid(q)[1])


def resolve(plan: WorkPlan, data_dir: str | Path, plan_path: Path | None = None,
            overrides: list[str] | None = None) -> list[ResolvedItem]:
    base = find_path(plan.base_config, plan_path)
    out: list[ResolvedItem] = []
    seen: dict[tuple[str, str], set[str]] = {}
    for i, item in enumerate(plan.items):
        exp_path = find_path(item.experiment, plan_path)
        raw_exp = load_yaml(exp_path) if exp_path.exists() else {}
        extra = {**plan.config_overrides, "orderings": plan.orderings, "schedule": plan.schedule,
                 "hardware": {**plan.config_overrides.get("hardware", {}),
                              "required_accelerator": plan.required_accelerator}}
        try:
            full, _ = load_config(exp_path, overrides, base_path=base, extra=extra)
        except ConfigError as e:
            raise PlanError(f"item {i}: {e}") from e
        if item.dataset not in full.datasets:
            raise PlanError(f"item {i}: dataset {item.dataset!r} is not part of {item.experiment} "
                            f"(datasets {full.datasets}; experiment file sets "
                            f"{raw_exp.get('datasets', 'base default')})")
        cfg = full.model_copy(update={"datasets": [item.dataset]})
        qids = select_qids(item, data_dir, plan_path, full.sample)
        key = (item.experiment, item.dataset)
        prev = seen.setdefault(key, set())
        overlap = prev & set(qids)
        if overlap:
            raise PlanError(f"item {i} overlaps an earlier item for {key}: {sorted(overlap)[:5]}")
        prev |= set(qids)
        from claimsqa.config.loader import config_hash
        out.append(ResolvedItem(i, item, cfg, config_hash(cfg), default_run_id(full), qids))
    return out
