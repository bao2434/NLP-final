"""Plain-text storage helpers: append-only JSON Lines files that stay readable in any editor.

Every store in the project (records, cache, contexts, PubMed results) is a `.jsonl` file: one JSON
object per line, appended and flushed after each write. A crash can only leave a truncated LAST
line; it is detected and removed when the file is opened, so later appends stay line-aligned.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

log = logging.getLogger(__name__)


def repair_trailing(path: Path) -> None:
    """Drop a truncated trailing line left by a crash (or add a missing final newline)."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - 1))
        if f.read(1) == b"\n":
            return
        f.seek(0)
        data = f.read()
    cut = data.rfind(b"\n") + 1
    try:
        json.loads(data[cut:].decode("utf-8"))
        with open(path, "ab") as f:
            f.write(b"\n")
    except (json.JSONDecodeError, UnicodeDecodeError):
        log.warning("removing truncated trailing line in %s", path)
        with open(path, "r+b") as f:
            f.truncate(cut)


def read_jsonl_tolerant(path: Path) -> Iterator[dict]:
    """Yield JSON objects; a corrupt line is skipped and logged."""
    path = Path(path)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                log.warning("skipping corrupt line %d in %s", i, path)


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str, separators=(", ", ": "))


class JsonlLog:
    """Append-only JSONL file with an in-memory index `key(obj) -> obj` (last line wins).

    `path=None` keeps everything in memory (tests, throwaway caches). `fsync=True` forces each line
    to disk (prediction records); otherwise lines are flushed to the OS, which survives a killed
    process.
    """

    def __init__(self, path: str | Path | None, key: Callable[[dict], Any],
                 merge: Callable[[dict, dict], dict] | None = None, fsync: bool = False,
                 readonly: bool = False):
        self.path = Path(path) if path else None
        self.key = key
        self.merge = merge
        self.fsync = fsync
        self.readonly = readonly
        self._lock = threading.Lock()  # several questions may run at once (--parallel)
        self.index: dict[Any, dict] = {}
        if self.path is not None:
            if not readonly:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                repair_trailing(self.path)
            for obj in read_jsonl_tolerant(self.path):
                self._add(obj)

    def _add(self, obj: dict) -> dict:
        k = self.key(obj)
        if self.merge is not None and k in self.index:
            obj = self.merge(self.index[k], obj)
        self.index[k] = obj
        return obj

    def get(self, k: Any) -> dict | None:
        return self.index.get(k)

    def __contains__(self, k: Any) -> bool:
        return k in self.index

    def __len__(self) -> int:
        return len(self.index)

    def values(self) -> Iterable[dict]:
        return self.index.values()

    def append(self, obj: dict) -> dict:
        if self.readonly:
            raise PermissionError(f"{self.path} opened read-only")
        line = dumps(obj) + "\n"
        with self._lock:
            if self.path is not None:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                    if self.fsync:
                        os.fsync(f.fileno())
            return self._add(obj)

    def rewrite(self, keep: Callable[[dict], bool]) -> None:
        """Rewrite the file with only the current entries that pass `keep` (compaction)."""
        self.index = {k: v for k, v in self.index.items() if keep(v)}
        if self.path is None:
            return
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for obj in self.index.values():
                f.write(dumps(obj) + "\n")
        os.replace(tmp, self.path)
