"""Config loading: base.yaml <- experiment yaml <- --set overrides (contracts/experiment-config.md)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from claimsqa.config.schema import ExperimentConfig


class ConfigError(ValueError):
    """Invalid configuration (exit code 2)."""


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_set(cfg: dict, assignment: str) -> dict:
    if "=" not in assignment:
        raise ConfigError(f"--set expects KEY=VALUE, got {assignment!r}")
    key, raw = assignment.split("=", 1)
    value = yaml.safe_load(raw) if raw != "" else ""
    parts = key.strip().split(".")
    cur = cfg
    for p in parts[:-1]:
        if p.isdigit() and isinstance(cur, list):
            cur = cur[int(p)]
            continue
        if p not in cur or not isinstance(cur[p], (dict, list)):
            cur[p] = {}
        cur = cur[p]
    last = parts[-1]
    if isinstance(cur, list) and last.isdigit():
        cur[int(last)] = value
    else:
        cur[last] = value
    return cfg


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def config_hash(cfg: dict | ExperimentConfig) -> str:
    data = cfg.model_dump(mode="json") if isinstance(cfg, ExperimentConfig) else cfg
    return hashlib.sha256(canonical_json(data).encode()).hexdigest()


def find_base(config_path: Path, explicit: str | Path | None = None) -> Path | None:
    if explicit:
        return Path(explicit)
    for parent in [config_path.parent, *config_path.parents]:
        cand = parent / "base.yaml"
        if cand.exists():
            return cand
        cand = parent / "configs" / "base.yaml"
        if cand.exists():
            return cand
    return None


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def resolve_dict(config_path: str | Path, overrides: list[str] | None = None,
                 base_path: str | Path | None = None, extra: dict | None = None) -> dict:
    config_path = Path(config_path)
    if not config_path.exists():
        raise ConfigError(f"config file not found: {config_path}")
    exp = load_yaml(config_path)
    base_file = exp.pop("base", None)
    if base_file and not base_path:
        base_path = (config_path.parent / base_file).resolve()
    base = find_base(config_path, base_path)
    merged: dict = load_yaml(base) if base and base.resolve() != config_path.resolve() else {}
    merged = deep_merge(merged, exp)
    if extra:
        merged = deep_merge(merged, extra)
    for s in overrides or []:
        merged = apply_set(merged, s)
    return merged


def load_config(config_path: str | Path, overrides: list[str] | None = None,
                base_path: str | Path | None = None,
                extra: dict | None = None) -> tuple[ExperimentConfig, str]:
    raw = resolve_dict(config_path, overrides, base_path, extra)
    try:
        cfg = ExperimentConfig.model_validate(raw)
    except Exception as e:  # pydantic.ValidationError or ValueError
        raise ConfigError(f"invalid config {config_path}: {e}") from e
    return cfg, config_hash(cfg)


def validate_methods(cfg: ExperimentConfig) -> None:
    """Check every arm's method is registered and its settings validate (needs discovery)."""
    from claimsqa.methods import get_method, load_plugins

    load_plugins(cfg.plugins)
    problems = []
    for arm in cfg.arms:
        try:
            m = get_method(arm.method)
        except KeyError as e:
            problems.append(f"arm {arm.name}: {e.args[0]}")
            continue
        try:
            m.Settings.model_validate(arm.settings)
        except Exception as e:
            problems.append(f"arm {arm.name}: invalid settings for {arm.method}: {e}")
    if problems:
        raise ConfigError("; ".join(problems))


DEFAULT_EXPERIMENT = Path("configs/experiments/exp1.yaml")


def load_default_config(explicit: str | Path | None = None):
    """The config for commands that only need shared settings (chunking, models, samples):
    `explicit` if given, else Experiment 1 (configs/base.yaml + exp1.yaml). base.yaml alone is not
    a complete experiment config."""
    if explicit:
        return load_config(explicit)
    here = Path(__file__).resolve().parents[3] / DEFAULT_EXPERIMENT   # repo checkout
    for cand in (DEFAULT_EXPERIMENT, here):
        if cand.exists():
            return load_config(cand)
    raise ConfigError(f"{DEFAULT_EXPERIMENT} not found (run from the project folder or pass --config)")
