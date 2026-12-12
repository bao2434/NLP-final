"""`--resume-from`: copy a previous output directory (read-only Kaggle input) into the writable
output directory. Existing files that are newer or equal are never overwritten."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)


def import_previous(src: str | Path, dst: str | Path) -> int:
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise FileNotFoundError(f"--resume-from path not found: {src}")
    if src.resolve() == dst.resolve():
        return 0
    n = 0
    for f in src.rglob("*"):
        if not f.is_file() or f.name.endswith("-shm"):  # keep -wal: it may hold recent writes
            continue
        target = dst / f.relative_to(src)
        if target.exists() and target.stat().st_mtime >= f.stat().st_mtime \
                and target.stat().st_size >= f.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        n += 1
    log.info("imported %d files from %s", n, src)
    return n
