"""Method plugin interface (contracts/method-plugin.md)."""

from __future__ import annotations

import abc
import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, ClassVar

from pydantic import BaseModel, ConfigDict

from claimsqa.records.schemas import MethodOutput, PreparedQuery, RetrievalResult

if TYPE_CHECKING:
    from claimsqa.methods.toolkit import Toolkit


class MethodSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    def settings_hash(self) -> str:
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class WorkUnitView:
    """Read-only, gold-free view of one (question, ordering) work unit."""

    qid: str
    dataset: str
    topic: str | None
    question_text: str
    options: dict[str, str]  # relabeled for this ordering
    ordering_index: int
    prepared_query: PreparedQuery | None
    retrieval: RetrievalResult | None


class Method(abc.ABC):
    name: ClassVar[str]
    Settings: ClassVar[type[MethodSettings]] = MethodSettings
    needs_retrieval: ClassVar[bool] = True

    def __init__(self, settings: MethodSettings, tools: Toolkit) -> None:
        self.settings = settings
        self.tools = tools

    @abc.abstractmethod
    def build_context(self, unit: WorkUnitView) -> MethodOutput: ...


_REGISTRY: dict[str, type[Method]] = {}


def register_method(name: str) -> Callable[[type[Method]], type[Method]]:
    def deco(cls: type[Method]) -> type[Method]:
        existing = _REGISTRY.get(name)
        if existing is not None and existing.__qualname__ != cls.__qualname__:
            raise ValueError(f"method name {name!r} is already registered by {existing!r}")
        if existing is not None and existing.__module__ != cls.__module__:
            raise ValueError(f"method name {name!r} is already registered by {existing!r}")
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def get_method(name: str) -> type[Method]:
    if name not in _REGISTRY:
        raise KeyError(f"unknown method {name!r}; valid methods: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_methods() -> dict[str, type[Method]]:
    return dict(sorted(_REGISTRY.items()))


def _unregister(name: str) -> None:  # tests only
    _REGISTRY.pop(name, None)
