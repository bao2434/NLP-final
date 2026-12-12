"""One triple per claim (paper Prompt 6) with three fallbacks applied strictly in order
(paper App. A.3): repair -> entity pair + relation -> SciSpaCy entities with `associated`."""

from __future__ import annotations

import re

from claimsqa.models.encoders import NER
from claimsqa.models.generator import Generator, GenParams
from claimsqa.prompts import Prompts
from claimsqa.records.schemas import Claim, Triple

_FIELD = {f: re.compile(rf"^[ \t]*\**[ \t]*{f}[ \t]*\**[ \t]*:[ \t]*(.*)$", re.M | re.I)
          for f in ("SUBJECT", "PREDICATE", "OBJECT")}
_ENTITY = re.compile(r"^[ \t]*ENTITY[ \t]*:[ \t]*(.+)$", re.M | re.I)
_RELATION = re.compile(r"^[ \t]*RELATION[ \t]*:[ \t]*(.+)$", re.M | re.I)


def _clean(v: str) -> str:
    return v.strip().strip("*\"'`[]").strip()


def parse_triple(text: str) -> tuple[dict[str, str] | None, str]:
    """Return (fields, problem). problem is '' on success."""
    found = {f: pat.search(text) for f, pat in _FIELD.items()}
    if not any(found.values()):
        return None, "malformed"
    fields = {}
    for f in ("SUBJECT", "PREDICATE", "OBJECT"):
        m = found[f]
        val = _clean(m.group(1)) if m else ""
        if not val:
            return None, f"missing the {f} field"
        fields[f.lower()] = val
    return fields, ""


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def first_two_distinct(items: list[str]) -> tuple[str, str] | None:
    seen: list[str] = []
    keys: set[str] = set()
    for it in items:
        it = _clean(it)
        if it and _norm(it) not in keys:
            keys.add(_norm(it))
            seen.append(it)
        if len(seen) == 2:
            return seen[0], seen[1]
    return None


class TripleExtractor:
    def __init__(self, generator: Generator, prompts: Prompts, ner: NER | None,
                 max_new: dict[str, int], seed: int = 42):
        self.generator = generator
        self.prompts = prompts
        self.ner = ner
        self.p_triple = GenParams(max_new.get("triple", 128), 0.0, seed)
        self.p_entity = GenParams(max_new.get("entity", 64), 0.0, seed)
        self.p_relation = GenParams(max_new.get("relation", 32), 0.0, seed)

    def extract(self, claims: list[Claim]) -> list[Claim]:
        if not claims:
            return []
        raw: dict[int, list[str]] = {i: [] for i in range(len(claims))}
        result: dict[int, Triple] = {}

        # Prompt 6
        outs = self.generator.generate(
            [self.prompts.render("triple_extract", claim=c.text) for c in claims], self.p_triple)
        failing: list[tuple[int, str, str]] = []
        for i, o in enumerate(outs):
            raw[i].append(o.text)
            fields, problem = parse_triple(o.text)
            if fields:
                result[i] = Triple(**fields, method="direct", raw_outputs=list(raw[i]))
            else:
                failing.append((i, o.text, problem))

        # Fallback 1: repair
        if failing:
            outs = self.generator.generate(
                [self.prompts.render("triple_repair", claim=claims[i].text, previous_output=prev,
                                     problem=prob) for i, prev, prob in failing], self.p_triple)
            still = []
            for (i, _, _), o in zip(failing, outs):
                raw[i].append(o.text)
                fields, _ = parse_triple(o.text)
                if fields:
                    result[i] = Triple(**fields, method="repair", raw_outputs=list(raw[i]))
                else:
                    still.append(i)
            failing_idx = still
        else:
            failing_idx = []

        # Fallback 2: entity pair, then relation
        if failing_idx:
            outs = self.generator.generate(
                [self.prompts.render("entity_pair", claim=claims[i].text) for i in failing_idx],
                self.p_entity)
            pairs: list[tuple[int, tuple[str, str]]] = []
            still = []
            for i, o in zip(failing_idx, outs):
                raw[i].append(o.text)
                pair = first_two_distinct(_ENTITY.findall(o.text))
                if pair:
                    pairs.append((i, pair))
                else:
                    still.append(i)
            if pairs:
                outs = self.generator.generate(
                    [self.prompts.render("relation", claim=claims[i].text, entity1=a, entity2=b)
                     for i, (a, b) in pairs], self.p_relation)
                for (i, (a, b)), o in zip(pairs, outs):
                    raw[i].append(o.text)
                    m = _RELATION.search(o.text)
                    rel = _clean(m.group(1)) if m else ""
                    if rel:
                        result[i] = Triple(subject=a, predicate=rel, object=b,
                                           method="entity_relation", raw_outputs=list(raw[i]))
                    else:
                        still.append(i)
            failing_idx = sorted(still)

        # Fallback 3: SciSpaCy entities, relation `associated`
        flags: dict[int, list[str]] = {}
        for i in failing_idx:
            pair = first_two_distinct(self.ner.entities(claims[i].text)) if self.ner else None
            if pair:
                result[i] = Triple(subject=pair[0], predicate="associated", object=pair[1],
                                   method="scispacy", raw_outputs=list(raw[i]))
            else:
                flags[i] = ["triple_failed"]

        return [c.model_copy(update={"triple": result.get(i), "triple_flags": flags.get(i, [])})
                for i, c in enumerate(claims)]
