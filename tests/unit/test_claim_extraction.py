from claimsqa.components.claim_extraction import ClaimExtractor, parse_additional, parse_claims
from claimsqa.models.fake import FakeGenerator
from claimsqa.prompts import Prompts

from helpers import chunk


def test_parse():
    assert parse_claims("CLAIM: a\n  CLAIM : b\nnoise\nCLAIM:   ") == ["a", "b"]
    assert parse_additional("NO_ADDITIONAL_CLAIMS") == []
    assert parse_additional("CLAIM: c") == ["c"]


def test_extract_dedup_and_ids():
    text = "Insulin lowers glucose. insulin   lowers glucose. Glucose fuels neurons."
    claims = ClaimExtractor(FakeGenerator(), Prompts()).extract([chunk("tb:d1:0", "d1", text)])
    assert [c.text for c in claims] == ["Insulin lowers glucose.", "Glucose fuels neurons."]
    assert claims[0].claim_id == "tb:d1:0#c1" and claims[0].source_document_id == "d1"
    assert all(c.extraction_pass == 1 for c in claims)
