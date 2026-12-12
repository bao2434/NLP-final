from claimsqa.components.entity_matching import ExactNormMatcher, UPGMAMatcher, is_numeric, norm_key
from claimsqa.models.encoders import FakeEmbedder


def test_exact_norm():
    m = ExactNormMatcher().match(["Type 2 Diabetes", " type 2  diabetes", "type ii diabetes"])
    assert m["Type 2 Diabetes"].entity_id == m[" type 2  diabetes"].entity_id
    assert m["type ii diabetes"].entity_id != m["Type 2 Diabetes"].entity_id
    assert norm_key("  A  b ") == "a b"


def test_upgma_merges_identical_and_isolates_numbers():
    m = UPGMAMatcher(FakeEmbedder(), 0.8).match(["insulin", "Insulin", "glucose", "50 mg", "50 mg/dl"])
    assert m["insulin"].entity_id == m["Insulin"].entity_id
    assert m["insulin"].entity_id != m["glucose"].entity_id
    assert m["50 mg"].entity_id != m["insulin"].entity_id
    assert is_numeric("12.5") and not is_numeric("vitamin b12")
