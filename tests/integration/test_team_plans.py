import json

import pandas as pd
import pytest

from claimsqa.eval.merge import MergeError, merge

from team_helpers import EXP1, EXP4, item, write_plan


def _plans(tmp_path, plan_id2="t-v1"):
    p1 = write_plan(tmp_path / "m1.json", "m1", [item(EXP1, "medqa", (0, 2)),
                                                 item(EXP1, "pubmedqa", (0, 3)),
                                                 item(EXP1, "mmlu", (0, 1)),
                                                 item(EXP4, "mmlu", (0, 1))])
    p2 = write_plan(tmp_path / "m2.json", "m2", [item(EXP1, "medqa", (2, 3)),
                                                 item(EXP1, "mmlu", (1, 3)),
                                                 item(EXP4, "mmlu", (1, 3))], plan_id=plan_id2)
    return p1, p2


def test_split_run_merge_equals_single_run(cli, tmp_path, data_dir):
    p1, p2 = _plans(tmp_path)
    o1, o2 = tmp_path / "o1", tmp_path / "o2"
    assert cli("run", "--plan", str(p1), output_dir=o1) == 0
    assert cli("run", "--plan", str(p2), output_dir=o2) == 0
    assert cli("status", "--plan", str(p1), output_dir=o1) == 0
    merged, warnings = merge([str(p1), str(p2)], [str(o1), str(o2)], tmp_path / "merged", data_dir)
    assert len(merged) == 2 and not warnings
    # single run over everything with one plan
    full = write_plan(tmp_path / "all.json", "all", [item(EXP1, "medqa", (0, 3)),
                                                    item(EXP1, "pubmedqa", (0, 3)),
                                                    item(EXP1, "mmlu", (0, 3)),
                                                    item(EXP4, "mmlu", (0, 3))])
    o3 = tmp_path / "o3"
    assert cli("run", "--plan", str(full), output_dir=o3) == 0
    for d in merged:
        assert cli("report", "--run-id", d.name, "--run-dir", str(d)) == 0
        assert cli("report", "--run-id", d.name, output_dir=o3) == 0
        a = pd.read_csv(d / "report" / "accuracy.csv")
        b = pd.read_csv(o3 / d.name / "report" / "accuracy.csv")
        pd.testing.assert_frame_equal(a, b)
        man = json.loads((d / "manifest.json").read_text())
        assert {m["member"] for m in man["members"]} == {"m1", "m2"}


def test_merge_rejects_bad_inputs(cli, tmp_path, data_dir):
    p1, p2 = _plans(tmp_path, plan_id2="other")
    with pytest.raises(MergeError, match="plan_id"):
        merge([str(p1), str(p2)], [str(tmp_path), str(tmp_path)], tmp_path / "m", data_dir)
    p1, _ = _plans(tmp_path)
    with pytest.raises(MergeError, match="not covered"):
        merge([str(p1)], [str(tmp_path)], tmp_path / "m", data_dir)
    p_overlap = write_plan(tmp_path / "m3.json", "m3", [item(EXP1, "medqa", (1, 3))])
    with pytest.raises(MergeError, match="assigned to both"):
        merge([str(p1), str(p_overlap)], [str(tmp_path), str(tmp_path)], tmp_path / "m",
              data_dir, partial=True)
