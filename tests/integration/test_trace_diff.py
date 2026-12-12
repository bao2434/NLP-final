from conftest import CONFIGS


def test_trace_and_diff(cli, tmp_path):
    assert cli("run", "--config", str(CONFIGS / "smoke_fake.yaml"), "--run-id", "t") == 0
    assert cli("report", "--run-id", "t") == 0
    out = tmp_path / "trace.md"
    assert cli("trace", "--run-id", "t", "--qid", "medqa:0000", "--arm", "P0",
               "--out", str(out)) == 0
    md = out.read_text(encoding="utf-8")
    for section in ("### Retrieval", "### Claims", "### Entities", "### Graph", "### Roots",
                    "#### Root summary", "### Final prompt", "### Raw output", "rank 1"):
        assert section in md, section
    assert "direct)" in md  # triple with its extraction method
    csv = tmp_path / "d.csv"
    assert cli("diff", "--run-id", "t", "--arms", "P,B1", "--out", str(csv)) == 0
    assert csv.read_text().startswith("qid,ordering,variant,qa_model,correct_arm")
