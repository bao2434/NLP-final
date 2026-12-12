from claimsqa.components.compression import Compressor
from claimsqa.components.entity_matching import ExactNormMatcher
from claimsqa.components.graph import build_graph
from claimsqa.components.layerwise import LayerwiseSummarizer, claim_layers
from claimsqa.config.schema import CompressionConfig
from claimsqa.models.encoders import FakeEmbedder
from claimsqa.models.fake import FakeGenerator
from claimsqa.models.tokenizer import WhitespaceTokenizer
from claimsqa.prompts import Prompts

from helpers import claim

# chain a-b-c-d-e plus a separate component x-y
CS = [claim("r", "a", "to", "b", 0.9), claim("l1", "b", "to", "c", 0.5),
      claim("l2", "c", "to", "d", 0.4), claim("l3", "d", "to", "e", 0.3),
      claim("o", "x", "to", "y", 0.8)]


def test_layers():
    g = build_graph(CS, ExactNormMatcher())
    assert claim_layers(g, "r") == [["r"], ["l1"], ["l2"], ["l3"]]
    assert claim_layers(g, "o") == [["o"]]


def test_summarize_component_only():
    g = build_graph(CS, ExactNormMatcher())
    gen, tok = FakeGenerator(), WhitespaceTokenizer()
    comp = Compressor(FakeEmbedder(), gen, Prompts(), tok, CompressionConfig())
    rs = LayerwiseSummarizer(gen, Prompts(), comp, tok).summarize(g, "r")
    assert rs.root_claim_id == "r" and rs.stats["component_claims"] == 4
    assert "x to y" not in rs.summary
    # outermost layer keeps original text, so prompt 5 runs for the inner layers only
    assert rs.stats["prompt5_calls"] == 3
    single = LayerwiseSummarizer(gen, Prompts(), comp, tok).summarize(g, "o")
    assert single.summary == "x to y." and single.stats["prompt5_calls"] == 0


class _CountingGen(FakeGenerator):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def generate(self, prompts, params, json_schema=None):
        self.calls += 1
        return super().generate(prompts, params, json_schema)


def test_summarize_many_equals_one_root_at_a_time():
    g = build_graph(CS, ExactNormMatcher())
    tok = WhitespaceTokenizer()
    roots = ["r", "l2", "o", "l1"]
    gen1 = _CountingGen()
    s1 = LayerwiseSummarizer(gen1, Prompts(), Compressor(FakeEmbedder(), gen1, Prompts(), tok,
                                                         CompressionConfig()), tok)
    one = [s1.summarize(g, r) for r in roots]
    gen2 = _CountingGen()
    s2 = LayerwiseSummarizer(gen2, Prompts(), Compressor(FakeEmbedder(), gen2, Prompts(), tok,
                                                         CompressionConfig()), tok)
    many = s2.summarize_many(g, roots)
    for a, b in zip(one, many):
        assert (a.root_claim_id, a.summary, a.layers, a.node_summaries) == \
               (b.root_claim_id, b.summary, b.layers, b.node_summaries)
        assert a.stats["prompt5_calls"] == b.stats["prompt5_calls"]
    # batched: one LLM call per layer step instead of one per root and layer
    assert gen2.calls < gen1.calls


def test_batched_compression_equals_one_at_a_time():
    tok = WhitespaceTokenizer()
    cfg = CompressionConfig(trigger_tokens=20, tokens_per_cluster=10, max_rounds=3)
    jobs = [([f"fact {k} about topic {j} " * 4 for k in range(6)], None, f"job{j}")
            for j in range(3)] + [(["short"], None, "small")]
    g1, g2 = _CountingGen(), _CountingGen()
    one = [Compressor(FakeEmbedder(), g1, Prompts(), tok, cfg).compress(t, 20, r, lab)
           for t, r, lab in jobs]
    many = Compressor(FakeEmbedder(), g2, Prompts(), tok, cfg).compress_many(jobs, 20)
    for a, b in zip(one, many):
        assert (a.texts, a.ranks, a.truncated, a.llm_calls) == (b.texts, b.ranks, b.truncated,
                                                                b.llm_calls)
        assert a.events == b.events
    assert g2.calls < g1.calls
