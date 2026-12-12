"""Single generation interface for every backend (constitution VI)."""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from typing import Any

from claimsqa.runner.cache import Cache, make_key
from claimsqa.runner.timing import charge_cached


@dataclass(frozen=True)
class GenParams:
    max_new_tokens: int = 512
    temperature: float = 0.0
    seed: int = 42


@dataclass
class GenResult:
    text: str
    n_in: int = 0
    n_out: int = 0
    seconds: float = 0.0
    cached: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def has_chat_template(tokenizer: Any) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


def render_chat(tokenizer: Any, prompt: str, template_kwargs: dict[str, Any] | None = None,
                bos: bool = False) -> str:
    """One user turn through the tokenizer's chat template. Some quantized repos (e.g. the
    Mistral-7B-Instruct-v0.1 AWQ build) ship no template: those get Mistral's instruct format
    ``[INST] prompt [/INST]``, which is what the original template renders. ``bos`` prepends
    the BOS token as text, for backends that tokenize without special tokens."""
    if has_chat_template(tokenizer):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
            **(template_kwargs or {}))
    text = f"[INST] {prompt} [/INST]"
    if bos and getattr(tokenizer, "bos_token", None):
        text = tokenizer.bos_token + text
    return text


class Generator(abc.ABC):
    """Each prompt is ONE user turn rendered through the model's chat template (no system role)."""

    name: str = "generator"
    fingerprint: dict[str, Any] = {}

    @abc.abstractmethod
    def generate(self, prompts: list[str], params: GenParams,
                 json_schema: dict | None = None) -> list[GenResult]: ...

    def generate_many(self, requests: list[tuple[list[str], GenParams, dict | None]]
                      ) -> list[list[GenResult]]:
        """Several independent generate calls; backends that can mix settings in one batch
        (vLLM) override this to run them as a single call."""
        return [self.generate(p, params, schema) for p, params, schema in requests]

    def close(self) -> None:  # release GPU memory
        return None


class CachedGenerator(Generator):
    """Consults the content-addressed cache per prompt and batches only the misses."""

    def __init__(self, inner: Generator, cache: Cache):
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.fingerprint = inner.fingerprint

    def generate(self, prompts: list[str], params: GenParams,
                 json_schema: dict | None = None) -> list[GenResult]:
        keys = [make_key("gen", self.fingerprint, p, params.max_new_tokens, params.temperature,
                         params.seed, json_schema) for p in prompts]
        out: list[GenResult | None] = [None] * len(prompts)
        miss_idx: list[int] = []
        for i, k in enumerate(keys):
            got = self.cache.get(k)
            if got is None:
                miss_idx.append(i)
                continue
            val, secs = got
            out[i] = GenResult(text=val["text"], n_in=val.get("n_in", 0),
                               n_out=val.get("n_out", 0), seconds=secs, cached=True)
            charge_cached(secs)
        # de-duplicate identical prompts within a batch
        uniq: dict[str, list[int]] = {}
        for i in miss_idx:
            uniq.setdefault(keys[i], []).append(i)
        if uniq:
            first = [idxs[0] for idxs in uniq.values()]
            t0 = time.perf_counter()
            results = self.inner.generate([prompts[i] for i in first], params, json_schema)
            per = (time.perf_counter() - t0) / max(1, len(first))
            for (k, idxs), r in zip(uniq.items(), results):
                secs = r.seconds or per
                self.cache.put(k, "gen", {"text": r.text, "n_in": r.n_in, "n_out": r.n_out}, secs)
                for j, i in enumerate(idxs):
                    out[i] = GenResult(text=r.text, n_in=r.n_in, n_out=r.n_out, seconds=secs,
                                       cached=j > 0)
        return [r for r in out if r is not None]

    def close(self) -> None:
        self.inner.close()
