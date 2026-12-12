"""Decided reduced scope (docs/experiment-scope.md): samples, PubMed top chunks, batched prep."""

import json
from collections import Counter

from claimsqa.config.loader import load_config
from claimsqa.data.sampling import (
    allocate,
    compute_sample,
    sample_path,
    stratified_sample,
    write_sample,
)
from claimsqa.models.encoders import FakeEmbedder
from claimsqa.retrieval.retrieve import pubmed_hits

from conftest import CONFIGS


def test_allocation_proportional_and_exact():
    q = allocate({"a": 62, "b": 122, "c": 66, "d": 79, "e": 46, "f": 125}, 250)
    assert sum(q.values()) == 250
    assert all(abs(q[s] - 250 * k / 500) <= 1 for s, k in
               {"a": 62, "b": 122, "c": 66, "d": 79, "e": 46, "f": 125}.items())


def test_stratified_sample_deterministic_and_interleaved():
    items = [(f"x:{i:04d}", "big" if i < 90 else "small") for i in range(100)]
    a = stratified_sample(items, 20, "s")
    assert a == stratified_sample(items, 20, "s") and len(set(a)) == 20
    assert Counter("big" if int(q[2:]) < 90 else "small" for q in a) == {"big": 18, "small": 2}
    # every prefix is roughly stratified: the first half already holds one "small"
    assert sum(int(q[2:]) >= 90 for q in a[:10]) == 1
    assert stratified_sample(items, 20, "other") != a


def test_base_config_scope():
    cfg, _ = load_config(CONFIGS / "experiments" / "exp1.yaml")
    assert cfg.orderings == 1
    assert cfg.sample.sizes == {"medqa": 500, "mmlu": 500, "pubmedqa": 300}
    assert cfg.sample.take == {"medqa": 300, "mmlu": 300}
    assert (cfg.pubmed.articles, cfg.pubmed.top_chunks) == (3, 6)
    assert "qwen3-8b" not in cfg.model_registry


def test_decided_experiments():
    """Exp 1: all five methods; Exp 2-4: P0 and P on MMLU; Exp 4 = 100 questions, strict."""
    arms = {}
    for e in ("exp1", "exp2", "exp3", "exp4"):
        cfg, _ = load_config(CONFIGS / "experiments" / f"{e}.yaml")
        arms[e] = [a.name for a in cfg.arms]
        assert cfg.strict_latency == (e == "exp4")
        if e != "exp1":
            assert cfg.datasets == ["mmlu"]
        if e != "exp4":
            assert all(a.settings.get("k") == 10 for a in cfg.arms if a.method == "claims")
    assert arms == {"exp1": ["B0", "B1", "B2", "P0", "P"], "exp2": ["P0", "P"],
                    "exp3": ["P0", "P"], "exp4": ["P0", "P"]}
    exp4, _ = load_config(CONFIGS / "experiments" / "exp4.yaml")
    assert exp4.sample.take == {"medqa": 300, "mmlu": 100} and exp4.variants == [10, 5]


def test_take_is_a_prefix_of_the_sample(data_dir, tmp_path):
    """sample.take keeps the first N of the run order (no new sample, nothing written)."""
    from claimsqa.config.schema import SampleConfig
    from claimsqa.runner.workplan import ordered_qids
    full = ordered_qids("mmlu", data_dir, SampleConfig(sizes={"mmlu": 3}, seed=7))
    cut = ordered_qids("mmlu", data_dir, SampleConfig(sizes={"mmlu": 3}, take={"mmlu": 2}, seed=7))
    assert cut == full[:2]
    # a random sample of a dataset that has no sample file is computed, not written
    before = sorted(p.name for p in (data_dir / "datasets").rglob("*"))
    ordered_qids("pubmedqa", data_dir, SampleConfig(sizes={"pubmedqa": 2}, seed=7))
    assert sorted(p.name for p in (data_dir / "datasets").rglob("*")) == before


def test_sample_written_and_reused(data_dir, tmp_path):
    import shutil

    data_dir = shutil.copytree(data_dir, tmp_path / "data")
    path, info = write_sample("mmlu", data_dir, 2, 7)
    assert path == sample_path(data_dir, "mmlu", 2, 7) and info["strata"] == "subject"
    from claimsqa.config.schema import SampleConfig
    from claimsqa.runner.workplan import ordered_qids
    got = ordered_qids("mmlu", data_dir, SampleConfig(sizes={"mmlu": 2}, seed=7))
    assert got == compute_sample("mmlu", data_dir, 2, 7)[0] and len(got) == 2
    assert ordered_qids("pubmedqa", data_dir, SampleConfig(sizes={"mmlu": 2}, seed=7))


def test_medqa_strata_from_original_file(data_dir, tmp_path):
    import shutil

    from claimsqa.data.datasets import load_dataset
    data_dir = shutil.copytree(data_dir, tmp_path / "data")  # the session fixture stays untouched
    qs = load_dataset("medqa", data_dir).questions
    orig = data_dir / "MedQA" / "data_clean" / "questions" / "US" / "4_options"
    orig.mkdir(parents=True)
    with open(orig / "phrases_no_exclude_test.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(qs):
            f.write(json.dumps({"question": q.text, "meta_info": "step1" if i % 2 else "step2&3"}) + "\n")
    _, info = compute_sample("medqa", data_dir, max(1, len(qs) - 1), 1)
    assert info["strata"] == "usmle_step" and info["medqa_steps_matched"] == 1.0


def _stored():
    docs = []
    for r, (pmid, words) in enumerate([("1", "kidney"), ("2", "insulin glucose"), ("3", "heart"),
                                       ("4", "insulin")], start=1):
        docs.append({"pmid": pmid, "title": "", "rank": r,
                     "chunks": [f"{words} chunk {n}" for n in range(3)]})
    return {"status": "ok", "docs": docs}


def test_pubmed_top_chunks_pooled_over_articles():
    emb = FakeEmbedder().embed
    hits = pubmed_hits(_stored(), articles=3, top_chunks=6, query="insulin glucose", embed=emb)
    assert len(hits) == 6
    assert {h.doc_id for h in hits} <= {"1", "2", "3"}            # 4th article not pooled
    assert all(h.doc_id == "2" for h in hits[:3])                 # best-matching chunks first
    assert [h.fused_rank for h in hits] == [1, 2, 3, 4, 5, 6]
    every = pubmed_hits(_stored(), articles=3, top_chunks=None)
    assert len(every) == 9                                        # paper procedure: all chunks


def test_batched_query_preparation():
    from claimsqa.models.fake import FakeGenerator
    from claimsqa.prompts import Prompts
    from claimsqa.retrieval.query_prep import generate_prepared, generate_prepared_batch

    gen, prompts = FakeGenerator(), Prompts("v1")
    items = [("Which hormone lowers glucose?", {"A": "insulin", "B": "glucagon"}),
             ("Which organ filters blood?", {"A": "kidney", "B": "lung"})]
    batch = generate_prepared_batch(items, gen, prompts, {}, 1)
    single = [generate_prepared(q, o, gen, prompts, {}, 1) for q, o in items]
    assert [b.query_hash for b in batch] == [s.query_hash for s in single]
