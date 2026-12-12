import pytest

from claimsqa.records.schemas import PredictionRecord
from claimsqa.records.store import ArtifactStore, DuplicateRecordError, RecordStore


def rec(qid="mmlu:0000", o=0, arm="P", variant=""):
    return PredictionRecord(run_id="r", qid=qid, ordering_index=o, arm=arm, qa_model="m",
                            variant=variant, dataset="mmlu", status="done", parsed_option="A")


def test_append_index_duplicate(tmp_path):
    s = RecordStore(tmp_path)
    s.append(rec())
    s.append(rec(o=1))
    s.append(rec(variant="k=5"))
    with pytest.raises(DuplicateRecordError):
        s.append(rec())
    s2 = RecordStore(tmp_path)
    assert len(s2.completed_keys()) == 3 and s2.has(rec(o=1).key())


def test_truncated_last_line_repaired(tmp_path):
    s = RecordStore(tmp_path)
    s.append(rec())
    with open(s.path, "a", encoding="utf-8") as f:
        f.write('{"run_id": "r", "qid": "mm')  # simulated crash mid-write
    s2 = RecordStore(tmp_path)
    assert len(list(s2.iter_records())) == 1
    s2.append(rec(o=1))
    assert len(list(RecordStore(tmp_path).iter_records())) == 2


def test_artifacts_roundtrip(tmp_path):
    a = ArtifactStore(tmp_path)
    ref = a.put("P", "mmlu:0001", 2, {"x": 1}, variant="k=5")
    assert ref.endswith(".json") and a.get(ref) == {"x": 1}
    assert '"x": 1' in (tmp_path / ref).read_text(encoding="utf-8")  # readable as text
