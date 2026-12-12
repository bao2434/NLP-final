import json

import pytest

from claimsqa.records.store import RecordStore

from conftest import CONFIGS

ARMS = {"B0", "B1", "B2", "P0", "P", "X3"}


@pytest.mark.parametrize("orderings", [1, 5])
def test_smoke_fake(cli, orderings):
    code = cli("run", "--config", str(CONFIGS / "smoke_fake.yaml"), "--run-id", "s",
               "--set", f"orderings={orderings}")
    assert code == 0
    recs = list(RecordStore(cli.out / "s").iter_records())
    assert len(recs) == 9 * orderings * len(ARMS)
    assert {r.arm for r in recs} == ARMS and all(r.status == "done" for r in recs)
    assert cli("report", "--run-id", "s") == 0
    rep = cli.out / "s" / "report"
    for f in ("summary.md", "accuracy.csv", "latency.csv", "p0_vs_p.csv", "report.json"):
        assert (rep / f).exists(), f
    assert list(rep.glob("winloss_*.csv"))
    data = json.loads((rep / "report.json").read_text())
    assert data["coverage"] == "complete" and data["shared_retrieval_check"]["passed"]
    assert data["provenance"]["models"]["mistral-7b-instruct-v0.1"]["revision"] == "fake"


def test_resume_after_budget_stop(cli):
    cfg = str(CONFIGS / "smoke_fake.yaml")
    assert cli("run", "--config", cfg, "--run-id", "r", "--max-units", "2") == 3
    n1 = len(list(RecordStore(cli.out / "r").iter_records()))
    assert n1 == 2 * len(ARMS)
    assert cli("report", "--run-id", "r") != 0  # incomplete without --partial
    assert cli("report", "--run-id", "r", "--partial") == 0
    assert cli("run", "--config", cfg, "--run-id", "r") == 0
    recs = list(RecordStore(cli.out / "r").iter_records())
    assert len(recs) == 9 * len(ARMS) and len({r.key() for r in recs}) == len(recs)
    man = json.loads((cli.out / "r" / "manifest.json").read_text())
    assert len(man["sessions"]) == 2


def test_config_change_needs_new_run_id(cli):
    cfg = str(CONFIGS / "smoke_fake.yaml")
    assert cli("run", "--config", cfg, "--run-id", "c", "--max-units", "1") == 3
    assert cli("run", "--config", cfg, "--run-id", "c", "--set", "retrieval.per_source_k=2") == 2


def test_invalid_config_exit_2(cli):
    assert cli("run", "--config", str(CONFIGS / "smoke_fake.yaml"), "--set",
               "arms=[{name: A, method: nope}]") == 2


def test_offline_missing_pubmed_records_failed_retrieval(cli, tmp_path, data_dir):
    import shutil
    d2 = tmp_path / "data2"
    shutil.copytree(data_dir, d2)
    (d2 / "pubmed_store.jsonl").unlink()
    from claimsqa.cli import main
    out = tmp_path / "o"
    code = main(["--data-dir", str(d2), "--output-dir", str(out), "run", "--config",
                 str(CONFIGS / "smoke_fake.yaml"), "--run-id", "f", "--max-units", "1",
                 "--time-budget", "100"])
    assert code == 3
    recs = list(RecordStore(out / "f").iter_records())
    st = {r.arm: r.status for r in recs}
    assert st["B0"] == "done" and st["P"] == "failed_retrieval"


def test_parallel_units_give_the_same_records(cli):
    """--parallel runs several questions at once; every record must equal the sequential run's."""
    cfg = str(CONFIGS / "smoke_fake.yaml")
    assert cli("run", "--config", cfg, "--run-id", "seq", "--parallel", "1") == 0
    assert cli("run", "--config", cfg, "--run-id", "par", "--parallel", "3",
               output_dir=cli.out.parent / "runs_par") == 0

    def norm(run_dir):
        out = {}
        for r in RecordStore(run_dir).iter_records():
            out[(r.qid, r.ordering_index, r.arm)] = (r.status, r.prompt, r.raw_output,
                                                     r.parsed_option, r.stats)
        return out

    seq, par = norm(cli.out / "seq"), norm(cli.out.parent / "runs_par" / "par")
    assert len(seq) == 9 * len(ARMS) and seq == par


def test_parallel_respects_max_units(cli):
    cfg = str(CONFIGS / "smoke_fake.yaml")
    assert cli("run", "--config", cfg, "--run-id", "pm", "--parallel", "3", "--max-units",
               "4") == 3
    assert len(list(RecordStore(cli.out / "pm").iter_records())) == 4 * len(ARMS)
