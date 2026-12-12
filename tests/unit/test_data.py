import pytest

from claimsqa.data.datasets import DatasetError, load_dataset, parse_items
from claimsqa.data.orderings import apply, make_orderings, map_back
from claimsqa.data.subsets import list_hash, read_subset, sort_qids, write_subset
from claimsqa.data.types import make_qid, parse_qid

from conftest import FIXTURES

DATA = FIXTURES / "data"


def test_load_file_order_and_ids():
    ds = load_dataset("mmlu", DATA)
    assert [q.qid for q in ds.questions] == ["mmlu:0000", "mmlu:0001", "mmlu:0002"]
    assert ds.questions[0].source_id == "anatomy-000" and ds.questions[0].topic == "anatomy"
    assert ds.gold["mmlu:0000"].answer_text == "Femur"
    assert len(load_dataset("pubmedqa", DATA).questions[0].options) == 3
    assert parse_qid(make_qid("medqa", 7)) == ("medqa", 7)


def test_bad_gold_letter():
    with pytest.raises(DatasetError):
        parse_items("medqa", {"0": {"question": "q", "options": {"A": "x", "B": "y", "C": "z",
                                                                 "D": "w"}, "answer": "E"}})


def test_orderings():
    q = load_dataset("pubmedqa", DATA).questions[0]
    o1 = make_orderings(q, 5, 42)
    assert o1 == make_orderings(q, 5, 42)
    assert o1[0].permutation == list(q.options)
    assert len({tuple(o.permutation) for o in o1}) == 5  # 5 of 6 permutations of 3 options
    for o in o1:
        shown = apply(q, o)
        for letter, text in shown.items():
            assert q.options[map_back(letter, o)] == text
    assert map_back(None, o1[1]) is None and map_back("Z", o1[1]) is None


def test_subsets(tmp_path):
    p = tmp_path / "s.txt"
    write_subset(p, ["mmlu:0002", "medqa:0001", "mmlu:0000"], header="x")
    ids = read_subset(p)
    assert sorted(ids) == sorted(["mmlu:0002", "medqa:0001", "mmlu:0000"])
    assert sort_qids(ids) == sort_qids(list(reversed(ids)))
    assert [q for q in sort_qids(ids) if q.startswith("mmlu")] == ["mmlu:0000", "mmlu:0002"]
    assert list_hash(["a", "b"]) == list_hash(["a", "b"]) != list_hash(["a"])
