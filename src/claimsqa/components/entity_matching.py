"""Entity matching strategies.

`exact_norm` (P): entities are equal iff `" ".join(s.lower().split())` is equal.
`upgma` (P_0): average-linkage clustering of bge-large embeddings at cosine >= 0.8; strings with
more than half numeric characters are never merged. No edit-distance matching anywhere
(constitution I).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from claimsqa.models.encoders import Embedder
from claimsqa.records.schemas import Entity


def norm_key(s: str) -> str:
    return " ".join(s.lower().split())


def is_numeric(s: str) -> bool:
    chars = [c for c in s if not c.isspace()]
    return bool(chars) and sum(c.isdigit() for c in chars) / len(chars) > 0.5


def representative(forms: list[str], counts: Counter) -> str:
    """Most frequent surface form; ties -> shortest, then lexicographic."""
    return min(forms, key=lambda f: (-counts[f], len(f), f))


def _entities(groups: list[list[str]], counts: Counter, matcher: str,
              numeric: set[str]) -> dict[str, Entity]:
    reps = [(representative(g, counts), g) for g in groups]
    reps.sort(key=lambda x: (x[0], sorted(x[1])))
    out: dict[str, Entity] = {}
    for i, (canon, forms) in enumerate(reps):
        ent = Entity(entity_id=f"e{i:05d}", canonical=canon, surface_forms=sorted(forms),
                     matcher=matcher, is_numeric=all(f in numeric for f in forms))  # type: ignore[arg-type]
        for f in forms:
            out[f] = ent
    return out


class ExactNormMatcher:
    name = "exact_norm"

    def match(self, surfaces: list[str]) -> dict[str, Entity]:
        counts = Counter(surfaces)
        groups: dict[str, list[str]] = {}
        for s in sorted(counts):
            groups.setdefault(norm_key(s), []).append(s)
        numeric = {s for s in counts if is_numeric(s)}
        return _entities(list(groups.values()), counts, "exact_norm", numeric)


class UPGMAMatcher:
    name = "upgma"

    def __init__(self, embedder: Embedder, threshold: float = 0.8):
        self.embedder = embedder
        self.threshold = threshold

    def match(self, surfaces: list[str]) -> dict[str, Entity]:
        counts = Counter(surfaces)
        uniq = sorted(counts)
        numeric = {s for s in uniq if is_numeric(s)}
        groups: list[list[str]] = [[s] for s in uniq if s in numeric]
        others = [s for s in uniq if s not in numeric]
        if len(others) == 1:
            groups.append(others)
        elif others:
            vecs = self.embedder.embed(others)
            dist = np.nan_to_num(pdist(vecs, metric="cosine"), nan=1.0)
            dist = np.clip(dist, 0.0, 2.0)
            z = linkage(dist, method="average")
            labels = fcluster(z, t=1.0 - self.threshold + 1e-9, criterion="distance")
            by: dict[int, list[str]] = {}
            for s, lab in zip(others, labels):
                by.setdefault(int(lab), []).append(s)
            groups.extend(by.values())
        return _entities(groups, counts, "upgma", numeric)


def get_matcher(name: str, embedder: Embedder | None = None, threshold: float = 0.8):
    if name == "exact_norm":
        return ExactNormMatcher()
    if name == "upgma":
        if embedder is None:
            raise ValueError("upgma matcher needs an embedder")
        return UPGMAMatcher(embedder, threshold)
    raise KeyError(f"unknown entity matcher {name!r}; valid: ['exact_norm', 'upgma']")
