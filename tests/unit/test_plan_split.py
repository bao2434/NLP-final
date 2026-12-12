import json

import pytest

from claimsqa.runner.plan_split import (
    PartitionError,
    check_partition,
    split,
    team_plans,
    write_plans,
)

from conftest import ROOT


def test_reproduces_committed_plans():
    for p in team_plans():
        ref = json.loads((ROOT / "plans" / f"{p['member']}.json").read_text())
        assert p["items"] == ref["items"]
        assert p["estimate"] == ref["estimate"]
        assert p["plan_id"] == ref["plan_id"] == "team4-v4"
        assert p["orderings"] == 1


def test_team_layout_is_an_exact_partition():
    plans = team_plans()
    check_partition(plans)   # every (experiment, dataset, position) exactly once
    by = {p["member"]: [(it["experiment"].split("/")[-1][:4], it["dataset"], tuple(it["range"]))
                        for it in p["items"]] for p in plans}
    assert by["member1"] == [("exp1", "medqa", (0, 300))]
    assert by["member2"] == [("exp1", "pubmedqa", (0, 300))]
    assert by["member4"][0] == ("exp4", "mmlu", (0, 100))   # Exp 4 first, on a fresh cache
    hours = [p["estimate"]["gpu_hours"] for p in plans]
    assert 100 < sum(hours) < 130 and max(hours) <= 32


def test_partition_errors_are_caught():
    plans = team_plans()
    plans[1]["items"].append({"experiment": "configs/experiments/exp1.yaml", "dataset": "medqa",
                              "range": [290, 300]})
    with pytest.raises(PartitionError, match="assigned to both"):
        check_partition(plans)
    plans = team_plans()
    plans[0]["items"][0]["range"] = [0, 299]
    with pytest.raises(PartitionError, match="not assigned"):
        check_partition(plans)
    plans = team_plans()
    plans[3]["items"].insert(0, plans[3]["items"].pop(1))   # Exp 1 before Exp 4
    with pytest.raises(PartitionError, match="before Exp 4"):
        check_partition(plans)


def test_partition_complete_and_balanced(tmp_path):
    plans = split(3, sizes={"medqa": 10, "pubmedqa": 10, "mmlu": 10})
    covered = {}
    for p in plans:
        for it in p["items"]:
            key = (it["experiment"], it["dataset"])
            covered.setdefault(key, []).append(tuple(it["range"]))
    for ranges in covered.values():
        ranges.sort()
        assert ranges[0][0] == 0 and ranges[-1][1] == 10
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    shares = [p["estimate"]["share"] for p in plans]
    assert max(shares) - min(shares) < 0.2
    assert len(write_plans(plans, tmp_path)) == 3


def test_committed_plans_validate():
    from claimsqa.runner.workplan import load_plan

    plans = [load_plan(ROOT / "plans" / f"member{i}.json") for i in range(1, 5)]
    assert {p.plan_id for p in plans} == {"team4-v4"}
    assert [p.member for p in plans] == ["member1", "member2", "member3", "member4"]
