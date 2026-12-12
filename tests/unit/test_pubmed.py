import httpx
import pytest

from claimsqa.config.schema import ChunkingConfig, PubMedConfig
from claimsqa.corpora.chunking import chunking_hash
from claimsqa.models.encoders import FakeEmbedder
from claimsqa.records.schemas import PreparedQuery
from claimsqa.retrieval.pubmed_client import PubMedClient, PubMedError
from claimsqa.retrieval.pubmed_store import PubMedStore


def handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "semantic_search" in url:  # real GLKB format (scripts/probe_glkb.py, 2026-12-10)
        assert "limit" in request.url.params and "top_k" not in request.url.params
        return httpx.Response(200, json=[
            ["1", "T1", "Insulin lowers glucose."],
            ["2", "T2", "Glucose fuels neurons."],
            ["3", "T3", "Metformin helps."],
            ["4", "T4", "extra"]])
    if "idconv" in url:
        assert "email" not in url  # privacy: no contact details sent
        pmid = request.url.params["ids"]
        return httpx.Response(200, json={"records": [{"pmid": pmid,
                                                      **({"pmcid": "PMC9"} if pmid == "1" else {})}]})
    if "BioC_json" in url:
        return httpx.Response(200, json=[{"documents": [{"passages": [
            {"infons": {"section_type": "INTRO"}, "text": "Full text about insulin."},
            {"infons": {"section_type": "REF"}, "text": "Reference list."},
            {"infons": {"section_type": "SUPPL"}, "text": "Supplementary appendix."}]}]}])
    return httpx.Response(404)


def test_fetch_with_full_text():
    """In PMC: semantic chunks of the full text replace the abstract; otherwise the abstract."""
    c = PubMedClient(PubMedConfig(min_interval_s=0), embed=FakeEmbedder().embed,
                     transport=httpx.MockTransport(handler))
    res = c.fetch("insulin", 3)
    assert res["status"] == "ok" and [d["pmid"] for d in res["docs"]] == ["1", "2", "3"]
    d1 = res["docs"][0]
    assert d1["pmcid"] == "PMC9" and d1["text_source"] == "pmc_fulltext"
    assert any("Full text" in ch for ch in d1["chunks"])
    assert not any("Reference" in ch or "Supplementary" in ch for ch in d1["chunks"])
    assert res["docs"][1]["chunks"] == ["Glucose fuels neurons."]
    assert res["docs"][1]["text_source"] == "abstract"
    assert res["chunking"] == chunking_hash(ChunkingConfig(splitter="builtin"))


def test_full_text_without_embedder_fails_loudly():
    c = PubMedClient(PubMedConfig(min_interval_s=0), transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="embedder"):
        c.fetch("insulin", 1)


def test_offline_only_raises():
    c = PubMedClient(PubMedConfig(offline_only=True))
    with pytest.raises(PubMedError):
        c.search("x")


def test_store_roundtrip(tmp_path):
    s = PubMedStore(tmp_path / "p.jsonl")
    pq = PreparedQuery(rewritten_question="r", hyde_choice="A", hyde_explanation="e",
                       query_text="q", query_hash="h")
    s.put_prepared("mmlu:0000", 1, pq)
    s.put_pubmed("mmlu:0000", 1, "h", {"status": "ok", "docs": []})
    s2 = PubMedStore(None, [tmp_path / "p.jsonl"])
    assert s2.get_prepared("mmlu:0000", 1) == pq
    assert s2.get_pubmed("mmlu:0000", 1)["status"] == "ok"
    assert s2.get_pubmed("mmlu:0000", 2) is None


def _recording_transport(seen):
    def h(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)
    return httpx.MockTransport(h)


def test_glkb_key_sent_to_glkb_only(monkeypatch):
    monkeypatch.setenv("GLKB_API_KEY", "sekret123")
    seen = []
    c = PubMedClient(PubMedConfig(min_interval_s=0), embed=FakeEmbedder().embed,
                     transport=_recording_transport(seen))
    c.fetch("insulin", 3)
    glkb = [r for r in seen if "semantic_search" in str(r.url)]
    ncbi = [r for r in seen if "ncbi" in str(r.url)]
    assert glkb and all(r.headers["Authorization"] == "Bearer sekret123" for r in glkb)
    assert ncbi and not any("sekret123" in str(r.url) or "Authorization" in r.headers
                            for r in ncbi)


def test_glkb_key_as_query_param(monkeypatch):
    monkeypatch.setenv("GLKB_API_KEY", "sekret123")
    seen = []
    cfg = PubMedConfig(min_interval_s=0, api_key_param="api_key")
    PubMedClient(cfg, transport=_recording_transport(seen)).search("insulin")
    assert seen[0].url.params["api_key"] == "sekret123"
    assert "Authorization" not in seen[0].headers


def test_refused_key_is_clear_and_redacted(monkeypatch):
    monkeypatch.setenv("GLKB_API_KEY", "sekret123")
    cfg = PubMedConfig(min_interval_s=0, retries=1, api_key_param="api_key")
    c = PubMedClient(cfg, transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(PubMedError) as e:
        c.search("x")
    assert "refused (401)" in str(e.value) and "sekret123" not in str(e.value)
    c = PubMedClient(cfg, transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(PubMedError) as e:
        c.search("x")
    assert "sekret123" not in str(e.value)
