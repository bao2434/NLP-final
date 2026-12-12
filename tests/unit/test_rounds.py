from claimsqa.runner.units import make_units


def test_ordering_rounds_and_item_order():
    items = [[("a:0", "a"), ("a:1", "a")], [("b:0", "b")]]
    u = make_units(items, 2)
    assert [(x.qid, x.ordering_index) for x in u] == [
        ("a:0", 0), ("a:1", 0), ("b:0", 0), ("a:0", 1), ("a:1", 1), ("b:0", 1)]
    u = make_units(items, 2, "item_order")
    assert [(x.qid, x.ordering_index) for x in u][:2] == [("a:0", 0), ("a:0", 1)]
