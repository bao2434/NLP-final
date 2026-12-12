"""Variant expansion: each experiment varies exactly one factor (constitution II)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from claimsqa.config.schema import ArmConfig, ExperimentConfig

K_METHODS = {"claims"}


@dataclass(frozen=True)
class Variant:
    id: str  # "" for single-variant experiments
    config: ExperimentConfig
    value: Any = None


def expand(cfg: ExperimentConfig) -> list[Variant]:
    f = cfg.varied_factor
    if f == "arm":
        return [Variant("", cfg)]
    out = []
    for v in cfg.variants:
        if f == "qa_model":
            new = cfg.model_copy(update={"models": cfg.models.model_copy(update={"qa_models": [v]})})
            vid = f"qa={v}"
        elif f == "corpus_level":
            new = cfg.model_copy(update={"corpus_level": v})
            vid = str(v)
        elif f == "k":
            arms = [ArmConfig(name=a.name, method=a.method,
                              settings={**a.settings, "k": v} if a.method in K_METHODS
                              else dict(a.settings)) for a in cfg.arms]
            new = cfg.model_copy(update={"arms": arms})
            vid = f"k={v}"
        else:  # pragma: no cover
            raise ValueError(f)
        out.append(Variant(vid, new, v))
    check_single_factor(cfg, out)
    return out


def _strip(cfg: ExperimentConfig, factor: str) -> dict:
    d = cfg.model_dump(mode="json")
    d.pop("variants", None)
    if factor == "qa_model":
        d["models"].pop("qa_models", None)
    elif factor == "corpus_level":
        d.pop("corpus_level", None)
    elif factor == "k":
        for a in d["arms"]:
            a["settings"].pop("k", None)
    return d


def check_single_factor(base: ExperimentConfig, variants: list[Variant]) -> None:
    ref = _strip(base, base.varied_factor)
    for v in variants:
        if _strip(v.config, base.varied_factor) != ref:
            raise ValueError(f"variant {v.id} changes more than {base.varied_factor!r}")


def context_signature(variant: Variant, arm: ArmConfig) -> str:
    """Everything that determines an arm's context. The QA model is NOT part of it, so Exp 2
    builds each context once and reuses it for every QA model."""
    c = variant.config
    blob = json.dumps({"corpus_level": c.corpus_level, "arm": arm.model_dump(mode="json"),
                       "pipeline": c.models.pipeline_llm, "retrieval": c.retrieval.model_dump(),
                       "compression": c.compression.model_dump(), "qa": c.qa.model_dump(),
                       "prompts": c.prompts_version, "seed": c.seed}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]
