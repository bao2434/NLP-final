import pytest
from pydantic import ValidationError

from claimsqa.methods import get_method, list_methods
from claimsqa.methods.base import Method, MethodSettings, _unregister, register_method
from claimsqa.methods.claims import Claims


def test_register_and_duplicate():
    @register_method("tmp_m")
    class M(Method):
        Settings = MethodSettings

        def build_context(self, unit):  # pragma: no cover
            raise NotImplementedError
    try:
        assert get_method("tmp_m") is M
        with pytest.raises(ValueError):
            @register_method("tmp_m")
            class M2(M):
                pass
    finally:
        _unregister("tmp_m")


def test_unknown_lists_valid():
    with pytest.raises(KeyError) as e:
        get_method("nope")
    for name in list_methods():
        assert name in str(e.value)


def test_presets_and_overrides():
    p0 = Claims.Settings(preset="P0")
    p = Claims.Settings(preset="P")
    assert (p0.entity_matcher, p0.root_selector, p0.test_summary) == ("upgma", "paper", True)
    assert (p.entity_matcher, p.root_selector, p.test_summary) == ("exact_norm", "topk", False)
    # P differs from P0 only in matcher and root selection (+ their switches)
    diff = {k for k in type(p0).model_fields if getattr(p0, k) != getattr(p, k)}
    assert diff == {"preset", "entity_matcher", "root_selector", "test_summary", "prune_overlap"}
    assert Claims.Settings(preset="P", entity_matcher="upgma").entity_matcher == "upgma"
    with pytest.raises(ValidationError):
        Claims.Settings(preset="P", bogus=1)
    with pytest.raises(ValidationError):
        Claims.Settings(k=0)
