from claimsqa.config.loader import load_config
from claimsqa.corpora.levels import sources_for
from claimsqa.models.encoders import FakeEmbedder
from claimsqa.records.schemas import PreparedQuery
from claimsqa.retrieval.pubmed_store import PubMedStore
from claimsqa.retrieval.retrieve import Retriever
from claimsqa.retrieval.rrf import rrf
from claimsqa.runner.cache import Cache

from conftest import CONFIGS


def test_rrf():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] == 1 and ids[1] == 3 and set(ids) == {1, 2, 3, 4}
    # LlamaIndex reciprocal_rerank: 0-based ranks
    assert abs(dict(fused)[1] - (1 / 60 + 1 / 61)) < 1e-12


def test_levels():
    assert sources_for("L1") == ("wiki_simple",)
    assert sources_for("L4")[-1] == "pubmed"


def test_retriever_per_source_and_shared(data_dir):
    cfg, _ = load_config(CONFIGS / "smoke_fake.yaml")
    store = PubMedStore(None, [data_dir / "pubmed_store.jsonl"])
    r = Retriever(cfg, data_dir, store, Cache(None), embed=FakeEmbedder().embed)
    pq = PreparedQuery(rewritten_question="insulin glucose", hyde_choice="A",
                       hyde_explanation="insulin lowers glucose", query_text="insulin lowers glucose",
                       query_hash="h")
    res = r.retrieve("medqa:0000", 0, pq, "L4")
    by_src = {}
    for h in res.hits:
        by_src.setdefault(h.source, set()).add(h.doc_id)
    assert set(by_src) == {"wiki_simple", "textbooks", "statpearls", "pubmed"}
    assert all(len(v) <= 3 for v in by_src.values())
    assert res.pubmed_status == "cached"
    assert r.retrieve("medqa:0000", 0, pq, "L4") == res
    l1 = r.retrieve("medqa:0000", 0, pq, "L1")
    assert {h.source for h in l1.hits} == {"wiki_simple"} and l1.pubmed_status == "not_in_level"
    wiki = [h for h in res.hits if h.source == "wiki_simple"]
    assert wiki[0].title == "Insulin"
    # decided scope: textbooks + PubMed only; Wikipedia and StatPearls are never opened
    tp = r.retrieve("medqa:0000", 0, pq, "TP")
    assert {h.source for h in tp.hits} == {"textbooks", "pubmed"} and tp.pubmed_status == "cached"
    t = Retriever(cfg, data_dir, store, Cache(None), embed=FakeEmbedder().embed)
    t.retrieve("medqa:0000", 0, pq, "T")
    assert set(t._sources) == {"textbooks"}


def test_scope_corpus_is_textbooks_and_pubmed():
    cfg, _ = load_config(CONFIGS / "experiments" / "exp1.yaml")
    assert cfg.corpus_level == "TP" and sources_for("TP") == ("textbooks", "pubmed")
    exp3, _ = load_config(CONFIGS / "experiments" / "exp3.yaml")
    assert exp3.variants == ["T", "TP"]


def test_offline_missing_pubmed_fails(data_dir):
    cfg, _ = load_config(CONFIGS / "smoke_fake.yaml")
    r = Retriever(cfg, data_dir, PubMedStore(None), Cache(None), embed=FakeEmbedder().embed)
    pq = PreparedQuery(rewritten_question="q", hyde_choice=None, hyde_explanation="",
                       query_text="q", query_hash="h")
    assert r.retrieve("medqa:0000", 0, pq, "L4").pubmed_status == "failed"


def test_chunk_unit_returns_top_chunks_and_bge_instruction(data_dir):
    from claimsqa.retrieval.local import HybridSource

    seen = []

    def embed(texts):
        seen.extend(texts)
        return FakeEmbedder().embed(texts)

    src = HybridSource("textbooks", data_dir / "corpora")
    hits = src.search("insulin glucose", per_source_k=3, embed=embed, unit="chunk",
                      query_instruction="Represent this question for searching relevant passages: ")
    assert 1 <= len(hits) <= 3 and [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert seen == ["Represent this question for searching relevant passages: insulin glucose"]
