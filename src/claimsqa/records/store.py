"""JSONL prediction-record store (checkpoint unit) and plain-JSON artifact store."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

from claimsqa.records.jsonl import read_jsonl_tolerant, repair_trailing
from claimsqa.records.schemas import PredictionRecord

__all__ = ["ArtifactStore", "DuplicateRecordError", "RecordStore", "read_jsonl_tolerant", "safe_name"]

log = logging.getLogger(__name__)


class DuplicateRecordError(ValueError):
    pass


class RecordStore:
    def __init__(self, run_dir: str | Path, filename: str = "records.jsonl"):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / filename
        self._keys: set[tuple] = set()
        self._lock = threading.Lock()
        repair_trailing(self.path)
        for obj in read_jsonl_tolerant(self.path):
            self._keys.add(PredictionRecord.model_validate(obj).key())

    def append(self, record: PredictionRecord) -> None:
        key = record.key()
        line = record.model_dump_json() + "\n"
        with self._lock:
            if key in self._keys:
                raise DuplicateRecordError(f"duplicate record key {key}")
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self._keys.add(key)

    def completed_keys(self) -> set[tuple]:
        return set(self._keys)

    def has(self, key: tuple) -> bool:
        return key in self._keys

    def iter_records(self, filt: Callable[[PredictionRecord], bool] | None = None
                     ) -> Iterator[PredictionRecord]:
        for obj in read_jsonl_tolerant(self.path):
            rec = PredictionRecord.model_validate(obj)
            if filt is None or filt(rec):
                yield rec


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(s: str) -> str:
    return _SAFE.sub("_", s)


class ArtifactStore:
    def __init__(self, run_dir: str | Path):
        self.root = Path(run_dir) / "artifacts"

    def rel_path(self, arm: str, qid: str, ordering: int, variant: str = "") -> str:
        v = f"__{safe_name(variant)}" if variant else ""
        return f"artifacts/{safe_name(arm)}/{safe_name(qid)}__{ordering}{v}.json"

    def put(self, arm: str, qid: str, ordering: int, obj: Any, variant: str = "") -> str:
        rel = self.rel_path(arm, qid, ordering, variant)
        path = self.root.parent / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, default=str, indent=1)
        os.replace(tmp, path)
        return rel

    def get(self, rel: str) -> Any:
        path = self.root.parent / rel
        if not path.exists() and rel.endswith(".json") and path.with_suffix(".json.gz").exists():
            import gzip  # artifacts written by earlier versions
            with gzip.open(path.with_suffix(".json.gz"), "rt", encoding="utf-8") as f:
                return json.load(f)
        with open(path, encoding="utf-8") as f:
            return json.load(f)
