"""Versioned prompt templates shipped as package data (contracts/prompts.md)."""

from __future__ import annotations

import hashlib
import string
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Iterable

PROMPT_NAMES: tuple[str, ...] = (
    "rewrite_question", "hyde", "claim_extract", "claim_verify", "triple_extract",
    "triple_repair", "entity_pair", "relation", "claim_of_interest", "layerwise_summary",
    "qa", "qa_no_context", "answer_extract",
)
PAPER_PROMPTS: tuple[str, ...] = (
    "hyde", "claim_extract", "claim_verify", "triple_extract", "claim_of_interest",
    "layerwise_summary", "qa", "qa_no_context", "answer_extract",
)
AUTHORED_PROMPTS: tuple[str, ...] = ("rewrite_question", "triple_repair", "entity_pair", "relation")


@dataclass(frozen=True)
class Template:
    name: str
    version: str
    text: str

    @property
    def placeholders(self) -> set[str]:
        return {f for _, f, _, _ in string.Formatter().parse(self.text) if f}

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def render(self, **vars: object) -> str:
        return self.text.format_map(_Strict(vars, self.name))


class _Strict(dict):
    def __init__(self, data: dict, name: str):
        super().__init__(data)
        self._name = name

    def __missing__(self, key: str) -> str:
        raise KeyError(f"prompt {self._name!r} is missing placeholder value {key!r}")


@lru_cache(maxsize=None)
def load(name: str, version: str = "v1") -> Template:
    pkg = resources.files("claimsqa.prompts").joinpath(version).joinpath(f"{name}.txt")
    text = pkg.read_text(encoding="utf-8")
    return Template(name=name, version=version, text=text)


def render(name: str, version: str = "v1", **vars: object) -> str:
    return load(name, version).render(**vars)


def prompt_hash(name: str, version: str = "v1") -> str:
    return load(name, version).sha256


def all_hashes(version: str = "v1") -> dict[str, str]:
    return {n: prompt_hash(n, version) for n in PROMPT_NAMES}


# ---- value formatting helpers (contracts/prompts.md "Formatting of inserted values") ----

def format_options(options: dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def format_letter_choices(letters: Iterable[str]) -> str:
    items = [f"({x})" for x in letters]
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} or {items[1]}"
    return ", ".join(items[:-1]) + f", or {items[-1]}"


def format_claim_lines(claims: Iterable[str]) -> str:
    return "\n".join(f"CLAIM: {c}" for c in claims)


def format_bullets(texts: Iterable[str]) -> str:
    return "\n".join(f"- {t}" for t in texts)


class Prompts:
    """Toolkit member: versioned loader bound to one prompts_version."""

    def __init__(self, version: str = "v1"):
        self.version = version

    def render(self, name: str, **vars: object) -> str:
        return render(name, self.version, **vars)

    def hash(self, name: str) -> str:
        return prompt_hash(name, self.version)
