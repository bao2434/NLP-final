"""Exp 4 (strict latency): own empty cache, one question at a time, separate answers, warm-up;
later runs reuse its cache read-only."""
import pytest

from claimsqa.records.store import RecordStore

from conftest import CONFIGS

EXP4 = str(CONFIGS / "fake" / "exp4.yaml")


def test_exp4_uses_its_own_cache_and_answers_each_method_alone(cli, monkeypatch):
    from claimsqa.qa import answer as answer_mod
    from claimsqa.runner import executor

    groups = []
    real = answer_mod.answer_questions

    def spy(gen, prompts, items, *a, **kw):
        groups.append(len(items))
        return real(gen, prompts, items, *a, **kw)

    monkeypatch.setattr(executor, "answer_questions", spy)
    assert cli("run", "--config", EXP4, "--run-id", "x4", "--parallel", "3") == 0
    own = cli.out / "cache-exp4_roots"
    assert (own / "OWNER.txt").read_text().strip() == "x4" and list(own.glob("*.jsonl"))
    # the shared cache got nothing from the strict run
    assert not list((cli.out / "cache").glob("*.jsonl"))
    assert groups and set(groups) == {1}            # one method per QA call
    recs = list(RecordStore(cli.out / "x4").iter_records())
    assert {r.arm for r in recs} == {"P0", "P"} and {r.variant for r in recs} == {"k=1", "k=3"}
    for r in recs:  # per-stage latency recorded for the CLAIMS stages
        assert {"claim_extraction", "summarization", "qa", "answer_extraction"} <= set(r.latency)


def test_exp4_refuses_a_cache_that_is_not_its_own(cli):
    own = cli.out / "cache-exp4_roots"
    own.mkdir(parents=True)
    (own / "gen.jsonl").write_text('{"key": "k", "stage": "gen", "seconds": 1, "value": {}}\n')
    assert cli("run", "--config", EXP4, "--run-id", "x4b") == 2
    (own / "OWNER.txt").write_text("another-run\n")
    assert cli("run", "--config", EXP4, "--run-id", "x4b") == 2


def test_exp4_resumes_with_its_own_cache(cli):
    assert cli("run", "--config", EXP4, "--run-id", "x4c", "--max-units", "1") == 3
    assert cli("run", "--config", EXP4, "--run-id", "x4c") == 0


def test_later_runs_reuse_exp4_work_read_only(cli, caplog):
    import logging
    assert cli("run", "--config", EXP4, "--run-id", "x4d") == 0
    n_own = sum(1 for f in (cli.out / "cache-exp4_roots").glob("*.jsonl")
                for _ in f.open(encoding="utf-8"))
    caplog.set_level(logging.INFO)
    assert cli("run", "--config", str(CONFIGS / "fake" / "exp3.yaml"), "--run-id", "x3") == 0
    assert "reusing cached work (read-only) from cache-exp4_roots" in caplog.text
    n_after = sum(1 for f in (cli.out / "cache-exp4_roots").glob("*.jsonl")
                  for _ in f.open(encoding="utf-8"))
    assert n_after == n_own   # Exp 4's cache is never written by another run


@pytest.mark.parametrize("workers", [2])
def test_queue_wait_is_not_counted_as_stage_time(workers):
    import threading
    import time

    from claimsqa.models.batching import BatchingGenerator
    from claimsqa.models.generator import Generator, GenParams, GenResult
    from claimsqa.runner.timing import Timer

    class Slow(Generator):
        name = "slow"
        fingerprint = {}

        def generate(self, prompts, params, json_schema=None):
            time.sleep(0.4)
            return [GenResult(text="x") for _ in prompts]

    g = BatchingGenerator(Slow(), max_wait=0.05)
    g.set_workers(workers)
    stage = {}

    def first():
        g.generate(["a"], GenParams(1))

    def second():
        time.sleep(0.1)  # arrives while the first call's batch runs: waits ~0.3 s in the queue
        t = Timer()
        with t("llm"):
            g.generate(["b"], GenParams(1))
        stage["llm"], stage["waited"] = t.stages["llm"], sum(t.waited.values())

    ts = [threading.Thread(target=first), threading.Thread(target=second)]
    for th in ts:
        th.start()
    for th in ts:
        th.join(10)
    assert stage["waited"] > 0.2 and stage["llm"] < 0.55   # ~0.4 s own compute, not ~0.7 s


def test_caches_carry_over_to_the_next_session(cli, tmp_path):
    """--resume-from copies the run, the shared cache and Exp 4's own cache: the next session
    continues Exp 4 (its cache is accepted as its own) and later runs reuse both caches."""
    s1, s2 = tmp_path / "session1", tmp_path / "session2"
    assert cli("run", "--config", EXP4, "--run-id", "r4", "--max-units", "1",
               output_dir=s1) == 3
    # a parallel run on other questions (PubMedQA first) writes the shared cache
    assert cli("run", "--config", str(CONFIGS / "smoke_fake.yaml"), "--run-id", "rs",
               "--max-units", "1", output_dir=s1) == 3
    assert cli("run", "--config", EXP4, "--run-id", "r4", "--resume-from", str(s1),
               output_dir=s2) == 0
    assert (s2 / "cache-exp4_roots" / "OWNER.txt").read_text().strip() == "r4"
    assert list((s2 / "cache").glob("*.jsonl"))          # shared cache came along too
    n4 = len(list(RecordStore(s2 / "r4").iter_records()))
    assert n4 == len(list(RecordStore(s1 / "r4").iter_records())) + 2 * 2 * 2  # 2 q x 2 arms x 2 k


def test_report_latency_only_from_the_strict_run(cli):
    import pandas as pd
    assert cli("run", "--config", EXP4, "--run-id", "rep4") == 0
    assert cli("report", "--run-id", "rep4") == 0
    rep = cli.out / "rep4" / "report"
    stages = pd.read_csv(rep / "latency_stages.csv")
    assert {"claim_extraction", "summarization", "qa", "end_to_end"} <= set(stages["stage"])
    assert {"P0[k=1]", "P0[k=3]", "P[k=1]", "P[k=3]"} <= set(stages["label"])
    assert "Latency per stage" in (rep / "summary.md").read_text()
    assert cli("run", "--config", str(CONFIGS / "fake" / "exp3.yaml"), "--run-id", "rep3") == 0
    assert cli("report", "--run-id", "rep3") == 0
    text = (cli.out / "rep3" / "report" / "summary.md").read_text()
    assert "NOT comparable" in text and not (cli.out / "rep3" / "report" /
                                             "latency_stages.csv").exists()


def test_exp4_settings_are_measured_independently(cli):
    """k = 1 never reuses k = 3's root summaries or answers (they would be charged an averaged
    share of a batch); shared claims are reused at their measured time. k = 3's work is stored
    under plain keys, which later experiments reuse."""
    assert cli("run", "--config", EXP4, "--run-id", "ind") == 0
    recs = list(RecordStore(cli.out / "ind").iter_records())
    for r in recs:
        if r.variant == "k=1":
            assert "summarization" not in r.cache_hits and "qa" not in r.cache_hits
            assert "root_selection" not in r.cache_hits
    p_k1 = [r for r in recs if r.variant == "k=1" and r.arm == "P0"]
    assert p_k1 and all("claim_extraction" in r.cache_hits for r in p_k1)  # memo, measured
    # every record measured query preparation (regenerated, not a store lookup)
    assert all(r.latency.get("query_prep", 0) > 0 for r in recs)
    # a later, ordinary run of the same settings (like member4's Exp 1 at k = 10) reuses the
    # first setting's work from Exp 4's cache, but not the second's
    assert cli("run", "--config", EXP4, "--run-id", "later", "--set", "strict_latency=false",
               "--set", "experiment=exp4_later") == 0
    later = list(RecordStore(cli.out / "later").iter_records())
    k3 = [r for r in later if r.variant == "k=3"]
    assert k3 and all({"claim_extraction", "summarization", "qa"} <= set(r.cache_hits)
                      for r in k3)


def test_cache_namespace_isolates_lookups(tmp_path):
    from claimsqa.runner.cache import Cache, namespace
    c = Cache(tmp_path / "c")
    c.put("k", "gen", {"v": 1}, 2.0)
    with namespace("variant:k=5"):
        assert c.get("k") is None
        c.put("k", "gen", {"v": 2}, 3.0)
        assert c.get("k") == ({"v": 2}, 3.0)
    assert c.get("k") == ({"v": 1}, 2.0)
    again = Cache(tmp_path / "c")          # persisted under separate keys
    assert again.get("k") == ({"v": 1}, 2.0)
    with namespace("variant:k=5"):
        assert again.get("k") == ({"v": 2}, 3.0)
    ro = Cache(tmp_path / "other", fallbacks=[Cache(tmp_path / "c", readonly=True)])
    with namespace("variant:k=5"):
        assert ro.get("k") == ({"v": 2}, 3.0)
