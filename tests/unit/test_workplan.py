import pytest

from claimsqa.runner.workplan import PlanError, load_plan, resolve, select_qids

from conftest import FIXTURES
from team_helpers import EXP1, EXP4, item, write_plan

DATA = FIXTURES / "data"


def test_resolve_range_and_ids(tmp_path):
    p = write_plan(tmp_path / "m1.json", "m1", [item(EXP1, "medqa", (0, 2)),
                                                item(EXP1, "mmlu", ids=["mmlu:0002", "mmlu:0000"]),
                                                item(EXP4, "mmlu", (1, 3))])
    res = resolve(load_plan(p), DATA, p)
    assert res[0].qids == ["medqa:0000", "medqa:0001"]
    assert res[1].qids == ["mmlu:0000", "mmlu:0002"]
    assert res[0].run_id == res[1].run_id != res[2].run_id  # same experiment = same run
    assert res[0].config.orderings == 1 and res[0].config.datasets == ["medqa"]
    assert res[0].shard["range"] == [0, 2]


@pytest.mark.parametrize("items", [
    [item(EXP1, "medqa", (0, 9))],                                     # out of range
    [item(EXP1, "medqa", (2, 1))],                                     # empty range
    [item(EXP1, "medqa", ids=["medqa:0042"])],                         # unknown id
    [item(EXP1, "medqa", (0, 2)), item(EXP1, "medqa", (1, 3))],        # overlap
    [item(EXP4, "medqa", (0, 1))],                                     # dataset not in experiment
    [{"experiment": str(EXP1), "dataset": "medqa", "range": [0, 1], "ids": ["medqa:0000"]}],
])
def test_invalid_plans(tmp_path, items):
    p = write_plan(tmp_path / "bad.json", "m", items)
    with pytest.raises(PlanError):
        resolve(load_plan(p), DATA, p)


def test_select_ids_sorted_file_order(tmp_path):
    p = write_plan(tmp_path / "m.json", "m", [item(EXP1, "pubmedqa", ids=["pubmedqa:0002",
                                                                         "pubmedqa:0001"])])
    assert select_qids(load_plan(p).items[0], DATA) == ["pubmedqa:0001", "pubmedqa:0002"]
