"""PubMed store keyed by (qid, ordering index): the PreparedQuery and the PubMed results
(FR-007a), as a plain JSONL file `pubmed_store.jsonl`. Each line holds one or both parts:

    {"qid": "medqa:0000", "ordering": 0, "query_hash": "...", "prepared": {...}}
    {"qid": "medqa:0000", "ordering": 0, "query_hash": "...", "pubmed": {"status": "ok", ...}}

Lines for the same (qid, ordering) are merged, later lines winning. Read-only input stores (e.g.
/kaggle/input/...) are consulted after the writable store in the output directory.
"""

from __future__ import annotations

from pathlib import Path

from claimsqa.records.jsonl import JsonlLog
from claimsqa.records.schemas import PreparedQuery

FILENAME = "pubmed_store.jsonl"


def _key(obj: dict) -> tuple[str, int]:
    return obj["qid"], int(obj["ordering"])


def _merge(old: dict, new: dict) -> dict:
    return {**old, **new}


class PubMedStore:
    def __init__(self, path: str | Path | None, inputs: list[str | Path] | None = None):
        if path is not None and Path(path).is_dir():
            path = Path(path) / FILENAME
        self.log = JsonlLog(path, _key, merge=_merge)
        self.path = self.log.path
        self.inputs: list[JsonlLog] = []
        for p in inputs or []:
            p = Path(p)
            if p.is_dir():
                p = p / FILENAME
            if p.exists() and (self.path is None or p.resolve() != self.path.resolve()):
                self.inputs.append(JsonlLog(p, _key, merge=_merge, readonly=True))

    def _find(self, qid: str, ordering: int, field: str) -> dict | None:
        for log in [self.log, *self.inputs]:
            obj = log.get((qid, int(ordering)))
            if obj is not None and obj.get(field):
                return obj
        return None

    def get_prepared(self, qid: str, ordering: int) -> PreparedQuery | None:
        obj = self._find(qid, ordering, "prepared")
        return PreparedQuery.model_validate(obj["prepared"]) if obj else None

    def get_pubmed(self, qid: str, ordering: int) -> dict | None:
        obj = self._find(qid, ordering, "pubmed")
        if obj is None:
            return None
        return {**obj["pubmed"], "query_hash": obj.get("query_hash")}

    def put_prepared(self, qid: str, ordering: int, pq: PreparedQuery) -> None:
        self.log.append({"qid": qid, "ordering": int(ordering), "query_hash": pq.query_hash,
                         "prepared": pq.model_dump(mode="json")})

    def put_pubmed(self, qid: str, ordering: int, query_hash: str, result: dict) -> None:
        self.log.append({"qid": qid, "ordering": int(ordering), "query_hash": query_hash,
                         "pubmed": result})

    def count(self) -> tuple[int, int]:
        vals = list(self.log.values())
        return sum(1 for v in vals if v.get("prepared")), sum(1 for v in vals if v.get("pubmed"))
