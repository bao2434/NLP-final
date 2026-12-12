from claimsqa.components.entity_matching import ExactNormMatcher
from claimsqa.components.graph import build_graph
from claimsqa.records.schemas import Claim

from helpers import claim


def test_graph_structure():
    cs = [claim("c1", "insulin", "lowers", "glucose", 0.9),
          claim("c2", "insulin", "reduces", "glucose", 0.5),   # parallel edge
          claim("c3", "glucose", "fuels", "neurons", 0.4),
          claim("c4", "atp", "powers", "muscle", 0.3),
          Claim(claim_id="c5", text="no triple", source_document_id="d", retrieved_chunk_id="x",
                extraction_pass=1)]
    g = build_graph(cs, ExactNormMatcher())
    assert set(g.claims) == {"c1", "c2", "c3", "c4"}
    assert g.g.number_of_edges() == 4
    assert set(g.neighbors("c1")) == {"c2", "c3"}
    assert set(g.component_of("c1")) == {"c1", "c2", "c3"}
    assert g.graph_hash() == build_graph(cs, ExactNormMatcher()).graph_hash()
    assert g.stats()


def test_entities_merged_across_sources():
    """One matcher over all claims: the same entity from Wikipedia and PubMed is one node."""
    from claimsqa.components.entity_matching import ExactNormMatcher
    from claimsqa.components.graph import build_graph
    from claimsqa.records.schemas import Claim, Triple

    def claim(cid, doc, s, r, o):
        return Claim(claim_id=cid, text=f"{s} {r} {o}", source_document_id=doc,
                     retrieved_chunk_id=cid.split("#")[0], extraction_pass=1,
                     triple=Triple(subject=s, predicate=r, object=o, method="direct"))
    g = build_graph([claim("wiki_simple:a:0#c1", "a", "Insulin", "lowers", "blood glucose"),
                     claim("pubmed:9:0#c1", "9", "insulin", "is secreted by", "beta cells"),
                     claim("statpearls:x_1:0#c1", "x_1", "Blood Glucose", "rises in", "diabetes")],
                    ExactNormMatcher())
    assert len(g.entities) == 4  # insulin, blood glucose, beta cells, diabetes
    ins = [e for e, ent in g.entities.items() if ent.canonical.lower() == "insulin"][0]
    assert {g.claims[c].source_document_id for c in g.claims_at(ins)} == {"a", "9"}
