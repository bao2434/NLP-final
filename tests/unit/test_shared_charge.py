"""A shared result is charged once per arm, including what it was built from."""
from claimsqa.methods.toolkit import Toolkit


class _Stub(Toolkit):
    def __init__(self):  # no config or models needed for the memo logic
        from claimsqa.runner.timing import Timer
        self.timer = Timer()
        self.artifacts = {}
        self._memo, self._charged, self._computing = {}, set(), []


def _work(tk, stage, secs):
    tk.timer.stages[stage] += secs


def test_claims_triples_graph_charged_once_per_arm():
    tk = _Stub()
    claims = lambda: tk.shared("claims", lambda: _work(tk, "claim_extraction", 10) or "C")  # noqa: E731
    triples = lambda: tk.shared("triples", lambda: (claims(), _work(tk, "triple_extraction", 5)))  # noqa: E731
    graph = lambda m: tk.shared(f"graph:{m}", lambda: (triples(), _work(tk, f"graph_{m}", 1)))  # noqa: E731

    # arm 1 (like B2): claims only
    tk.begin_arm()
    claims()
    assert dict(tk.timer.stages) == {"claim_extraction": 10}
    # arm 2 (like P0): triples, then a graph built on them; claims reused -> charged once
    t = tk.begin_arm()
    triples()
    graph("a")
    assert t.stages["claim_extraction"] == 10 and t.stages["triple_extraction"] == 5
    assert t.stages["graph_a"] == 1
    # arm 3 (like P): everything reused except its own graph; no double counting
    t = tk.begin_arm()
    triples()
    graph("b")
    triples()
    assert t.stages["claim_extraction"] == 10 and t.stages["triple_extraction"] == 5
    assert t.stages["graph_b"] == 1 and "graph_a" not in t.stages
