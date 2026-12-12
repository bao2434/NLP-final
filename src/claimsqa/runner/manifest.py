"""Run manifest (FR-021): resolved config, hashes, models actually loaded, corpus versions,
question list, orderings, deviations, hardware, sessions."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from claimsqa import __version__
from claimsqa.config.loader import ConfigError, config_hash
from claimsqa.config.schema import ExperimentConfig
from claimsqa.records.schemas import RunManifest

SHARD_FIELDS = ("datasets", "question_list")


def no_shard_dict(cfg: ExperimentConfig) -> dict:
    d = cfg.model_dump(mode="json")
    for f in SHARD_FIELDS:
        d.pop(f, None)
    return d


def no_shard_hash(cfg: ExperimentConfig) -> str:
    return config_hash(no_shard_dict(cfg))


def default_run_id(cfg: ExperimentConfig) -> str:
    return f"{cfg.experiment}-{no_shard_hash(cfg)[:8]}"


def code_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5, cwd=Path(__file__).parent).stdout.strip()
    except Exception:
        sha = ""
    return f"{__version__}+{sha}" if sha else __version__


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class ManifestStore:
    def __init__(self, run_dir: str | Path):
        self.path = Path(run_dir) / "manifest.json"
        self.data: RunManifest | None = None
        if self.path.exists():
            self.data = RunManifest.model_validate_json(self.path.read_text(encoding="utf-8"))

    def open(self, run_id: str, cfg: ExperimentConfig, cfg_hash: str, **fields: Any) -> RunManifest:
        ns = no_shard_hash(cfg)
        if self.data is not None:
            if self.data.config_hash_no_shard and self.data.config_hash_no_shard != ns:
                raise ConfigError(
                    f"run {run_id!r} exists with a different configuration "
                    f"({self.data.config_hash_no_shard[:8]} vs {ns[:8]}); use a new --run-id")
            for k, v in fields.items():
                if v is not None:
                    setattr(self.data, k, v)
            self.data.resolved_config = cfg.model_dump(mode="json")
            self.data.config_hash = cfg_hash
        else:
            self.data = RunManifest(run_id=run_id, experiment=cfg.experiment, created_at=now(),
                                    resolved_config=cfg.model_dump(mode="json"),
                                    config_hash=cfg_hash, config_hash_no_shard=ns,
                                    seed=cfg.seed, code_version=code_version(),
                                    deviations=list(cfg.deviations), **fields)
        self.save()
        return self.data

    def start_session(self) -> int:
        assert self.data is not None
        self.data.sessions.append({"start": now(), "end": None, "units_completed": 0,
                                   "host": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "local")})
        self.save()
        return len(self.data.sessions) - 1

    def end_session(self, idx: int, units: int, exit_code: int) -> None:
        assert self.data is not None
        self.data.sessions[idx].update({"end": now(), "units_completed": units,
                                        "exit_code": exit_code})
        self.save()

    def update(self, **fields: Any) -> None:
        assert self.data is not None
        for k, v in fields.items():
            setattr(self.data, k, v)
        self.save()

    def add_deviations(self, items: list[str]) -> None:
        assert self.data is not None
        for d in items:
            if d not in self.data.deviations:
                self.data.deviations.append(d)
        self.save()

    def save(self) -> None:
        assert self.data is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data.model_dump(mode="json"), indent=2, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, self.path)
