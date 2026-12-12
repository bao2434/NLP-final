from claimsqa.components.entity_matching import ExactNormMatcher
from claimsqa.components.graph import build_graph
from claimsqa.components.relevance import Relevance
from claimsqa.components.root_selection import PaperSelector, TopKSelector
from claimsqa.models.encoders import FakeReranker
from claimsqa.models.fake import FakeGenerator
from claimsqa.prompts import Prompts

from helpers import claim

CS = [claim("c1", "insulin", "lowers", "glucose", 0.9), claim("c2", "glucose", "fuels", "neurons", 0.8),
      claim("c3", "atp", "powers", "muscle", 0.7), claim("c4", "femur", "is", "bone", 0.1)]


def test_topk_order():
    g = build_graph(CS, ExactNormMatcher())
    sel = TopKSelector(2).select(g, "q", "q")
    assert [r["claim_id"] for r in sel.roots] == ["c1", "c2"] and sel.strategy == "topk"
    few = TopKSelector(10).select(g, "q", "q")
    assert len(few.roots) == 4 and "fewer_than_k_roots" in few.flags


def test_paper_prunes_adjacent_without_refill():
    g = build_graph(CS, ExactNormMatcher())
    sel = PaperSelector(3, FakeGenerator(), Prompts(), Relevance(FakeReranker())).select(
        g, "insulin glucose", "insulin glucose")
    ids = [r["claim_id"] for r in sel.roots]
    assert len(sel.test_summaries) == 3
    assert not ({"c1", "c2"} <= set(ids))  # adjacent claims never both kept
    assert len(ids) + len(sel.pruned) == 3  # no refill
