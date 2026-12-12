"""Deterministic stand-in generator for CPU tests and the fixture smoke run.

Responses are chosen by prompt type (detected from the prompt text) unless a regex rule from a
YAML file (`tests/fixtures/fake_llm.yaml`: list of {match, response}) matches first.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from claimsqa.models.generator import Generator, GenParams, GenResult

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")
_STOP = {"the", "a", "an", "of", "to", "in", "and", "is", "are", "with", "for", "on", "by"}


def _between(text: str, start: str, end: str | None = None) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    i += len(start)
    if end is None:
        return text[i:]
    j = text.find(end, i)
    return text[i:j] if j >= 0 else text[i:]


def _options(prompt: str) -> dict[str, str]:
    block = _between(prompt, "Answer Options:")
    opts = {}
    for m in re.finditer(r"(?m)^\s*([A-E])\.\s*(.+)$", block):
        opts[m.group(1)] = m.group(2).strip()
    return opts


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _triple_from_claim(claim: str) -> str:
    words = [w for w in _WORD.findall(claim)]
    if len(words) < 3:
        return "SUBJECT: \nPREDICATE: \nOBJECT: "
    obj = [w for w in words[2:] if w.lower() not in _STOP] or words[2:]
    return f"SUBJECT: {words[0].lower()}\nPREDICATE: {words[1].lower()}\nOBJECT: {' '.join(obj).lower()}"


class FakeGenerator(Generator):
    def __init__(self, name: str = "fake-llm", rules_path: str | Path | None = None):
        self.name = name
        self.fingerprint = {"backend": "fake", "name": name}
        self.rules: list[tuple[re.Pattern, str]] = []
        if rules_path and Path(rules_path).exists():
            data = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8")) or []
            for r in data:
                self.rules.append((re.compile(r["match"], re.S), r["response"]))
        self.calls = 0

    def respond(self, prompt: str) -> str:
        for pat, resp in self.rules:
            if pat.search(prompt):
                return resp
        if "Rewrite the following biomedical question" in prompt:
            return _between(prompt, "Question:", "\nAnswer Options:").strip()
        if "Choose the correct response and explain" in prompt:
            opts = _options(prompt)
            first = next(iter(opts), "A")
            return f"The correct answer is ({first}). {opts.get(first, '')} is supported."
        if "Extract ALL claims" in prompt:
            text = _between(prompt, "\nText: ")
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 3]
            return "\n".join(f"CLAIM: {s}" for s in sents)
        if "find any ADDITIONAL claims" in prompt:
            return "NO_ADDITIONAL_CLAIMS"
        if "was supposed to contain exactly one triple" in prompt:
            return _triple_from_claim(_between(prompt, "Claim: ", "\nPrevious output:"))
        if "subject-predicate-object triples" in prompt:
            return _triple_from_claim(prompt.rsplit("Claim: ", 1)[-1])
        if "Identify the two most important entities" in prompt:
            words = [w for w in _WORD.findall(_between(prompt, "Claim: ")) if w.lower() not in _STOP]
            return "\n".join(f"ENTITY: {w.lower()}" for w in words[:2])
        if "Describe the relationship between the two entities" in prompt:
            return "RELATION: related to"
        if "Main Claim:" in prompt:
            return "Analysis: " + _between(prompt, "Main Claim:", "\n").strip()
        if "You are tasked with enriching" in prompt:
            claims = _between(prompt, "The claims to contextualize are:\n", "\nProduce a summary")
            ctx = _between(prompt, "supports the above claims:\n", "\nThe claims to contextualize")
            claims = " ".join(c.strip("- ").strip() for c in claims.splitlines() if c.strip())
            ctx = " ".join(c.strip("- ").strip() for c in ctx.splitlines() if c.strip())
            out = f"Summary: {claims}"
            if ctx:
                out += f" Context: {ctx[:200]}"
            return out[:600]
        if "You are an evaluation machine" in prompt:
            provided = _between(prompt, "[BEGIN PROVIDED ANSWER]", "[END PROVIDED ANSWER]")
            found = re.findall(r"\(([A-E])\)", provided)
            return json.dumps({"answer": found[-1].lower()}) if found else "{}"
        if "Answer Options:" in prompt and "Question:" in prompt:
            opts = _options(prompt)
            ctx = set(_words(_between(prompt, "Contexts:", "\nQuestion:")))
            best = next(iter(opts), "A")
            if ctx:
                scores = {k: len(set(_words(v)) & ctx) for k, v in opts.items()}
                best = max(scores, key=lambda k: (scores[k], -ord(k)))
            return f"Based on the evidence, the final answer is ({best})."
        return "OK"

    def generate(self, prompts: list[str], params: GenParams,
                 json_schema: dict | None = None) -> list[GenResult]:
        out = []
        for p in prompts:
            self.calls += 1
            text = self.respond(p)
            out.append(GenResult(text=text, n_in=len(p.split()), n_out=len(text.split()),
                                 seconds=0.0))
        return out
