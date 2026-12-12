from claimsqa.components.compression import Compressor
from claimsqa.config.schema import CompressionConfig
from claimsqa.models.encoders import FakeEmbedder
from claimsqa.models.fake import FakeGenerator
from claimsqa.models.tokenizer import WhitespaceTokenizer
from claimsqa.prompts import Prompts


def make():
    return Compressor(FakeEmbedder(), FakeGenerator(), Prompts(), WhitespaceTokenizer(),
                      CompressionConfig(trigger_tokens=50, tokens_per_cluster=40, max_rounds=3))


def test_no_compression_under_budget():
    res = make().compress(["a b c", "d e"], 100)
    assert res.texts == ["a b c", "d e"] and res.llm_calls == 0 and not res.events


def test_compresses_or_truncates_to_budget():
    texts = [" ".join(f"word{i}_{j}" for j in range(30)) for i in range(8)]
    res = make().compress(texts, 60, ranks=list(range(8)))
    assert sum(WhitespaceTokenizer().count(t) for t in res.texts) <= 60
    assert res.events and res.llm_calls >= 1
    assert res.ranks == sorted(res.ranks)


def test_deterministic():
    texts = [" ".join(f"w{i}_{j}" for j in range(30)) for i in range(6)]
    assert make().compress(texts, 60).texts == make().compress(texts, 60).texts
