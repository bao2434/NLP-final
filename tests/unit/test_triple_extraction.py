from claimsqa.components.triple_extraction import TripleExtractor, first_two_distinct, parse_triple
from claimsqa.models.encoders import FakeNER
from claimsqa.models.fake import FakeGenerator
from claimsqa.prompts import Prompts
from claimsqa.records.schemas import Claim

MAX = {"triple": 128, "entity": 64, "relation": 32}


def mk(text):
    return Claim(claim_id="c1", text=text, source_document_id="d", retrieved_chunk_id="x",
                 extraction_pass=1)


def test_parse_triple():
    f, p = parse_triple("SUBJECT: insulin\nPREDICATE: lowers\nOBJECT: glucose")
    assert f == {"subject": "insulin", "predicate": "lowers", "object": "glucose"} and p == ""
    assert parse_triple("SUBJECT: a\nPREDICATE: \nOBJECT: c") == (None, "missing the PREDICATE field")
    assert parse_triple("nonsense") == (None, "malformed")


def test_first_two_distinct():
    assert first_two_distinct(["A", "a", "B"]) == ("A", "B")
    assert first_two_distinct(["A"]) is None


def test_direct():
    out = TripleExtractor(FakeGenerator(), Prompts(), FakeNER(), MAX).extract(
        [mk("Insulin lowers glucose.")])
    assert out[0].triple.method == "direct" and out[0].triple.subject == "insulin"


class NoNER:
    def entities(self, text):
        return []


def test_fallback_chain_to_scispacy_then_failure(tmp_path):
    rules = tmp_path / "r.yaml"
    rules.write_text('- {match: "SUBJECT", response: "garbage"}\n'
                     '- {match: "entit", response: "none"}\n'
                     '- {match: ".", response: "x"}\n')
    gen = FakeGenerator(rules_path=rules)
    out = TripleExtractor(gen, Prompts(), FakeNER(), MAX).extract([mk("Insulin lowers Glucose")])
    t = out[0].triple
    assert (t.method, t.predicate, t.subject, t.object) == ("scispacy", "associated", "Insulin",
                                                            "Glucose")
    out = TripleExtractor(gen, Prompts(), NoNER(), MAX).extract([mk("lowercase words only here")])
    assert out[0].triple is None and out[0].triple_flags == ["triple_failed"]
