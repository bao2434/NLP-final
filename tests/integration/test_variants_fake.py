import json

from claimsqa.records.store import RecordStore

from conftest import CONFIGS


def test_exp2_contexts_reused(cli):
    assert cli("run", "--config", str(CONFIGS / "fake" / "exp2.yaml"), "--run-id", "x2") == 0
    recs = list(RecordStore(cli.out / "x2").iter_records())
    assert {r.qa_model for r in recs} == {"mistral-7b-instruct-v0.1", "biomistral-7b"}
    assert len(recs) == 3 * 2 * 2
    p = [r for r in recs if r.arm == "P"]
    # one artifact (context) per question, shared by all QA models
    assert len({r.method_output_ref for r in p}) == 3
    assert cli("report", "--run-id", "x2") == 0
    rep = json.loads((cli.out / "x2" / "report" / "report.json").read_text())
    assert "exp2_models" in rep


def test_exp3_and_exp4_variants(cli):
    assert cli("run", "--config", str(CONFIGS / "fake" / "exp3.yaml"), "--run-id", "x3") == 0
    recs = list(RecordStore(cli.out / "x3").iter_records())
    assert {r.variant for r in recs} == {"T", "TP"}
    assert cli("run", "--config", str(CONFIGS / "fake" / "exp4.yaml"), "--run-id", "x4") == 0
    recs = list(RecordStore(cli.out / "x4").iter_records())
    assert {r.variant for r in recs} == {"k=1", "k=3"}
    roots = {(r.arm, r.variant): r.stats["n_roots"] for r in recs if r.qid == "mmlu:0000"}
    # k really reaches the method: at most k roots, and k=1 differs from k=3
    for arm in ("P0", "P"):
        assert roots[(arm, "k=1")] <= 1 and roots[(arm, "k=1")] < roots[(arm, "k=3")] <= 3
    for x in ("x3", "x4"):
        assert cli("report", "--run-id", x) == 0
