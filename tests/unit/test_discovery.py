from claimsqa.methods import list_methods


def test_builtin_methods_discovered():
    assert {"no_retrieval", "flat_rag", "claim_rag", "claims", "example_top3_chunks"} <= set(
        list_methods())
