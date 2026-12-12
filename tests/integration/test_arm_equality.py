from claimsqa.records.store import ArtifactStore, RecordStore

from conftest import CONFIGS


def test_arms_share_retrieval_and_claims(cli):
    assert cli("run", "--config", str(CONFIGS / "smoke_fake.yaml"), "--run-id", "e") == 0
    recs = list(RecordStore(cli.out / "e").iter_records())
    by = {}
    for r in recs:
        if r.arm != "B0":
            by.setdefault((r.qid, r.ordering_index), set()).add(r.retrieval_ref)
    assert by and all(len(v) == 1 for v in by.values())
    arts = ArtifactStore(cli.out / "e")
    for r in recs:
        if r.arm == "P0":
            p = next(x for x in recs if x.arm == "P" and x.qid == r.qid
                     and x.ordering_index == r.ordering_index)
            a0 = arts.get(r.method_output_ref)["method_output"]["artifacts"]["claims"]
            a1 = arts.get(p.method_output_ref)["method_output"]["artifacts"]["claims"]
            assert a0 == a1
