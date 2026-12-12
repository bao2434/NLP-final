"""Team plans (contracts/work-plan.md, FR-033).

`team_plans()` writes the decided four-member layout (docs/experiment-scope.md): one dataset of
Exp 1 each for members 1 and 2; MMLU Exp 1-3 split between members 3 and 4, and the latency
experiment (Exp 4, MMLU 0-99, one question at a time) first in member 4's plan, so member 4's
later Exp 1-3 work on MMLU 0-99 reuses it. `check_partition()` proves every (experiment,
dataset, question position) is assigned to exactly one member.

`split()` is the older cost-balanced splitter, kept for other team sizes. Questions are laid out in the sequence MedQA -> PubMedQA -> MMLU (run order: the stratified
sample of docs/experiment-scope.md, so ranges index positions in it); member i's shard
ends at the question boundary whose cumulative cost is nearest to i x total / N. All arms and
orderings of a question stay together, and MMLU Experiments 2-4 are co-located with Exp 1.
"""

from __future__ import annotations

import json
from pathlib import Path

# Per-question cost relative to one unit. Decided scope: Exp 2 has 2 QA models (Qwen dropped),
# Exp 3 one extra level (T; TP is Exp 1's), Exp 4 two k values (15 dropped).
DEFAULT_WEIGHTS = {"exp1": 1.40, "exp2": 0.027, "exp3": 0.2, "exp4": 0.06}
DATASET_SIZES = {"medqa": 500, "pubmedqa": 500, "mmlu": 500}   # sample sizes (configs/base.yaml)
PLAN_ID = "team4-v4"
ORDERINGS = 1
SEQUENCE = ("medqa", "pubmedqa", "mmlu")
EXP_PATHS = {e: f"configs/experiments/{e}.yaml" for e in DEFAULT_WEIGHTS}
EXP_DATASETS = {"exp1": ("medqa", "pubmedqa", "mmlu"), "exp2": ("mmlu",), "exp3": ("mmlu",),
                "exp4": ("mmlu",)}
MMLU_ITEM_ORDER = ("exp1", "exp4", "exp3", "exp2")


# Questions per experiment and dataset (configs: sample.take; Exp 4 takes the first 100 MMLU).
SCOPE = {"exp1": {"medqa": 300, "pubmedqa": 300, "mmlu": 300}, "exp2": {"mmlu": 300},
         "exp3": {"mmlu": 300}, "exp4": {"mmlu": 100}}
# Estimated GPU hours per question (docs/experiment-scope.md): Exp 1-3 run 3 questions at a time,
# Exp 4 one at a time; Exp 1-3 on questions Exp 4 already did mostly come from its cache.
HOURS_PER_Q = {"exp1": 0.10, "exp2": 0.007, "exp3": 0.04, "exp4": 0.20}
HOURS_PER_Q_AFTER_EXP4 = {"exp1": 0.01, "exp2": 0.007, "exp3": 0.04}
# member -> [(experiment, dataset, (start, end))] in run order
TEAM_LAYOUT: dict[str, list[tuple[str, str, tuple[int, int]]]] = {
    "member1": [("exp1", "medqa", (0, 300))],
    "member2": [("exp1", "pubmedqa", (0, 300))],
    "member3": [("exp1", "mmlu", (100, 300)), ("exp3", "mmlu", (100, 300)),
                ("exp2", "mmlu", (100, 300))],
    "member4": [("exp4", "mmlu", (0, 100)), ("exp1", "mmlu", (0, 100)),
                ("exp3", "mmlu", (0, 100)), ("exp2", "mmlu", (0, 100))],
}


def team_plans(plan_id: str = PLAN_ID, orderings: int = ORDERINGS,
               required_accelerator: str = "T4x2") -> list[dict]:
    plans = []
    for member, layout in TEAM_LAYOUT.items():
        items, hours = [], 0.0
        did_exp4 = set()
        for exp, ds, (lo, hi) in layout:
            items.append({"experiment": EXP_PATHS[exp], "dataset": ds, "range": [lo, hi]})
            for i in range(lo, hi):
                rate = (HOURS_PER_Q_AFTER_EXP4 if (ds, i) in did_exp4 and exp != "exp4"
                        else HOURS_PER_Q)
                hours += rate[exp] * orderings
            if exp == "exp4":
                did_exp4 |= {(ds, i) for i in range(lo, hi)}
        plans.append({
            "plan_version": 1, "plan_id": plan_id, "member": member,
            "description": describe(items), "base_config": "configs/base.yaml",
            "config_overrides": {}, "schedule": "ordering_rounds", "orderings": orderings,
            "required_accelerator": required_accelerator, "required_inputs": ["claimsqa"],
            "items": items, "estimate": {"gpu_hours": round(hours, 1)}})
    total = sum(p["estimate"]["gpu_hours"] for p in plans)
    for p in plans:
        p["estimate"]["share"] = round(p["estimate"]["gpu_hours"] / total, 2)
    check_partition(plans)
    return plans


class PartitionError(ValueError):
    pass


def check_partition(plans: list[dict], scope: dict[str, dict[str, int]] | None = None) -> None:
    """Every (experiment, dataset, position) in `scope` is assigned to exactly one member, and
    nothing outside it; Exp 4 comes before any other item on its questions in a member's plan."""
    scope = scope or SCOPE
    owner: dict[tuple[str, str, int], str] = {}
    problems: list[str] = []
    for p in plans:
        for it in p["items"]:
            exp = Path(it["experiment"]).stem
            ds, (lo, hi) = it["dataset"], it["range"]
            n = scope.get(exp, {}).get(ds)
            if n is None or hi > n:
                problems.append(f"{p['member']}: {exp} {ds} [{lo},{hi}) is outside the scope "
                                f"({n or 0} questions)")
            for i in range(lo, hi):
                key = (exp, ds, i)
                if key in owner:
                    problems.append(f"{exp} {ds} position {i} assigned to both {owner[key]} "
                                    f"and {p['member']}")
                    break
                owner[key] = p["member"]
        exp4_items = [k for k, it in enumerate(p["items"]) if "exp4" in it["experiment"]]
        for k in exp4_items:
            it = p["items"][k]
            for j, other in enumerate(p["items"][:k]):
                if (other["dataset"] == it["dataset"] and other["range"][0] < it["range"][1]
                        and it["range"][0] < other["range"][1]):
                    problems.append(f"{p['member']}: item {j} touches Exp 4's questions before "
                                    "Exp 4 runs (its timing would reuse earlier work)")
    for exp, per_ds in scope.items():
        for ds, n in per_ds.items():
            missing = [i for i in range(n) if (exp, ds, i) not in owner]
            if missing:
                problems.append(f"{exp} {ds}: {len(missing)} positions not assigned "
                                f"(e.g. {missing[:3]})")
    if problems:
        raise PartitionError("; ".join(problems[:10]))


def question_cost(dataset: str, weights: dict[str, float], orderings: int,
                  experiments: tuple[str, ...]) -> float:
    return orderings * sum(weights[e] for e in experiments if dataset in EXP_DATASETS[e])


def load_weights(path: str | Path | None) -> dict[str, float]:
    if not path:
        return dict(DEFAULT_WEIGHTS)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if all(k in data for k in DEFAULT_WEIGHTS):
        return {k: float(data[k]) for k in DEFAULT_WEIGHTS}
    # a smoke report.json: per-unit seconds = sum of mean end-to-end latency over its arms
    exp = str(data.get("provenance", {}).get("experiment", ""))
    secs = sum(float(r.get("mean_end_to_end") or 0) for r in data.get("latency", []))
    key = next((k for k in DEFAULT_WEIGHTS if exp.startswith(k)), None)
    if key is None or secs <= 0:
        raise ValueError(f"cannot derive weights from {path}")
    w = dict(DEFAULT_WEIGHTS)
    scale = secs / w[key]
    return {k: (secs if k == key else v * scale) / scale for k, v in w.items()}


def split(members: int, plan_id: str = PLAN_ID, orderings: int = ORDERINGS,
          weights: dict[str, float] | None = None,
          experiments: tuple[str, ...] = ("exp1", "exp2", "exp3", "exp4"),
          sizes: dict[str, int] | None = None, required_accelerator: str = "T4x2") -> list[dict]:
    weights = weights or dict(DEFAULT_WEIGHTS)
    sizes = sizes or dict(DATASET_SIZES)
    seq = [(d, i) for d in SEQUENCE for i in range(sizes.get(d, 0))]
    costs = [question_cost(d, weights, orderings, experiments) for d, _ in seq]
    cum = [0.0]
    for c in costs:
        cum.append(cum[-1] + c)
    total = cum[-1]
    bounds = [0]
    for m in range(1, members):
        target = m * total / members
        pos = min(range(bounds[-1], len(seq) + 1), key=lambda p: (abs(cum[p] - target), p))
        bounds.append(pos)
    bounds.append(len(seq))
    plans = []
    for m in range(members):
        lo, hi = bounds[m], bounds[m + 1]
        items = []
        for d in SEQUENCE:
            idx = [i for (dd, i) in seq[lo:hi] if dd == d]
            if not idx:
                continue
            rng = [idx[0], idx[-1] + 1]
            exps = MMLU_ITEM_ORDER if d == "mmlu" else ("exp1",)
            for e in exps:
                if e in experiments and d in EXP_DATASETS[e]:
                    items.append({"experiment": EXP_PATHS[e], "dataset": d, "range": rng})
        cost = cum[hi] - cum[lo]
        plans.append({
            "plan_version": 1, "plan_id": plan_id, "member": f"member{m + 1}",
            "description": describe(items), "base_config": "configs/base.yaml",
            "config_overrides": {}, "schedule": "ordering_rounds", "orderings": orderings,
            "required_accelerator": required_accelerator,
            "required_inputs": ["claimsqa"],
            "items": items,
            "estimate": {"cost_units": int(round(cost)), "share": round(cost / total, 2)}})
    return plans


def describe(items: list[dict]) -> str:
    parts = []
    for it in items:
        e = Path(it["experiment"]).stem
        parts.append(f"{e} {it['dataset']} [{it['range'][0]},{it['range'][1]})")
    return "; ".join(parts)


def cost_table(plans: list[dict]) -> str:
    if all("gpu_hours" in p["estimate"] for p in plans):
        lines = ["member    gpu_hours  share  items (in run order)"]
        for p in plans:
            lines.append(f"{p['member']:<9} {p['estimate']['gpu_hours']:>9}  "
                         f"{p['estimate']['share']:.2f}   {p['description']}")
        total = sum(p["estimate"]["gpu_hours"] for p in plans)
        lines.append(f"total     {total:>9.1f}")
        return "\n".join(lines)
    lines = ["member    cost_units  share   items"]
    for p in plans:
        lines.append(f"{p['member']:<9} {p['estimate']['cost_units']:>10}  "
                     f"{p['estimate']['share']:.3f}  {p['description']}")
    return "\n".join(lines)


def write_plans(plans: list[dict], out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in plans:
        path = out / f"{p['member']}.json"
        path.write_text(json.dumps(p, indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    return paths
