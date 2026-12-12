import logging

from claimsqa.runner.progress import Progress


def test_progress_line(caplog):
    caplog.set_level(logging.INFO, "claimsqa.progress")
    p = Progress("run r", total=10, done=4, budget_minutes=60)
    p.score("P", True)
    p.score("P", False)
    p.score("B0", None)          # unknown correctness is ignored
    p.unit_done("mmlu:0001/0", 12.0)
    line = caplog.records[-1].getMessage()
    assert "progress 5/10 (50.0%)" in line and "mmlu:0001/0 12s" in line
    assert "ETA" in line and "budget left" in line and "acc P 50% (n=2)" in line
    for _ in range(5):
        p.unit_done("x", 1.0)
    assert "all done" in caplog.records[-1].getMessage()
