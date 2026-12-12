from __future__ import annotations

import logging
import sys
from pathlib import Path

_FMT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: str = "INFO", output_dir: str | Path | None = None,
                  run_id: str | None = None) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for h in list(root.handlers):
        if getattr(h, "_claimsqa", False):
            root.removeHandler(h)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter(_FMT))
    sh._claimsqa = True  # type: ignore[attr-defined]
    root.addHandler(sh)
    if output_dir is not None:
        logdir = Path(output_dir) / "logs"
        logdir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logdir / f"{run_id or 'claimsqa'}.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter(_FMT))
        fh._claimsqa = True  # type: ignore[attr-defined]
        root.addHandler(fh)
