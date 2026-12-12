from claimsqa.models.fake import FakeGenerator
from claimsqa.models.generator import CachedGenerator, GenParams
from claimsqa.runner.cache import Cache, make_key
from claimsqa.runner.timing import Timer


def test_key_stable_and_sensitive():
    assert make_key("gen", {"a": 1, "b": 2}, "x") == make_key("gen", {"b": 2, "a": 1}, "x")
    assert make_key("gen", "x") != make_key("gen", "y")


def test_roundtrip_reopen_and_plain_files(tmp_path):
    import json
    d = tmp_path / "cache"
    c = Cache(d)
    c.put("k", "gen", {"v": [1, 2]}, 1.5)
    line = json.loads((d / "gen.jsonl").read_text(encoding="utf-8"))
    assert line == {"key": "k", "stage": "gen", "seconds": 1.5, "value": {"v": [1, 2]}}
    c2 = Cache(d)
    assert c2.get("k") == ({"v": [1, 2]}, 1.5)
    ro = Cache(d, readonly=True)
    assert ro.get("k")[0] == {"v": [1, 2]}
    fb = Cache(None, fallbacks=[ro])
    assert fb.get("k")[1] == 1.5


def test_truncated_last_line_is_dropped(tmp_path):
    d = tmp_path / "cache"
    Cache(d).put("a", "gen", "x", 1.0)
    with open(d / "gen.jsonl", "a", encoding="utf-8") as f:
        f.write('{"key": "b", "sta')  # killed mid-write
    c = Cache(d)
    assert c.get("a") is not None and c.get("b") is None
    c.put("c", "gen", "y", 1.0)
    assert Cache(d).count() == 2


def test_cached_generator_charges_original_seconds():
    cache = Cache(None)
    gen = CachedGenerator(FakeGenerator(), cache)
    p = "Rewrite the following biomedical question\nQuestion: q?\nAnswer Options:\nA. x"
    r1, = gen.generate([p], GenParams())
    assert not r1.cached
    key = next(iter(cache._index))
    cache._index[key]["seconds"] = 2.0
    t = Timer()
    with t("rewrite"):
        r2, = gen.generate([p], GenParams())
    assert r2.cached and r2.text == r1.text
    assert t.stages["rewrite"] >= 2.0 and "rewrite" in t.cache_hits
