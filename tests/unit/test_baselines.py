from claimsqa.config.loader import load_config
from claimsqa.methods import get_method
from claimsqa.methods.base import WorkUnitView
from claimsqa.methods.toolkit import Toolkit
from claimsqa.models.registry import ModelHub
from claimsqa.prompts import Prompts
from claimsqa.records.schemas import RetrievalResult
from claimsqa.runner.cache import Cache

from conftest import CONFIGS
from helpers import chunk

HITS = [chunk(f"textbooks:d{i}:0", f"d{i}", t, rank=i + 1) for i, t in enumerate([
    "Insulin lowers glucose. Insulin is a hormone.", "Femur is a bone.",
    "Glucagon raises glucose.", "ATP powers muscle.", "Insulin lowers glucose. Beta cells."])]


def setup(**over):
    cfg, _ = load_config(CONFIGS / "smoke_fake.yaml", [f"{k}={v}" for k, v in over.items()])
    tools = Toolkit(cfg, ModelHub(cfg, Cache(None)), Cache(None), Prompts())
    unit = WorkUnitView(qid="medqa:0000", dataset="medqa", topic=None,
                        question_text="Which hormone lowers glucose?",
                        options={"A": "Insulin", "B": "Glucagon"}, ordering_index=0,
                        prepared_query=None,
                        retrieval=RetrievalResult(query_hash="h", corpus_level="L2", hits=HITS,
                                                  pubmed_status="not_in_level"))
    tools.begin_unit()
    tools.begin_arm()
    return tools, unit


def build(method, settings, **over):
    tools, unit = setup(**over)
    cls = get_method(method)
    return cls(cls.Settings(**settings), tools).build_context(unit)


def test_b0():
    out = build("no_retrieval", {})
    assert out.context == "" and out.qa_prompt == "qa_no_context"


def test_b1_top_k_and_format():
    out = build("flat_rag", {"top_k_chunks": 2})
    assert out.context.startswith("[1] (textbooks: T) ") and "[3]" not in out.context
    assert "Insulin" in out.context.split("\n\n")[0]


def test_b1_drops_whole_chunks_to_fit():
    out = build("flat_rag", {"top_k_chunks": 5}, **{"qa.max_context_tokens": 12})
    assert "truncated" in out.flags and out.context_tokens <= 12
    assert out.context.endswith(".")


def test_b2_dedup_and_bullets():
    out = build("claim_rag", {"top_n_claims": 30})
    lines = out.context.splitlines()
    assert all(line.startswith("- ") for line in lines)
    assert lines.count("- Insulin lowers glucose.") == 1
    assert lines[0] in ("- Insulin lowers glucose.", "- Insulin is a hormone.")


def test_p0_and_p_share_claims():
    tools, unit = setup()
    cls = get_method("claims")
    p0 = cls(cls.Settings(preset="P0", k=2), tools).build_context(unit)
    tools.begin_arm()
    p = cls(cls.Settings(preset="P", k=2), tools).build_context(unit)
    assert p0.artifacts["claims"] == p.artifacts["claims"]
    assert p.artifacts["root_selection"]["strategy"] == "topk"
    assert p0.artifacts["root_selection"]["strategy"] == "paper"
    assert p.context and "claim_extraction" in tools.timer.cache_hits
