"""Recursive K-Means compression (paper App. A.5; research R11/R19).

If the texts exceed `budget` tokens: embed, cluster with K-Means
(n_clusters = max(2, ceil(tokens / tokens_per_cluster)), capped by the number of texts, seeded),
summarize each cluster with Prompt 5 (members as `claims`, empty `context_summaries`), and repeat
until it fits or `max_rounds` is reached; then cut in priority order and flag `truncated`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from claimsqa.config.schema import CompressionConfig
from claimsqa.models.encoders import Embedder
from claimsqa.models.generator import Generator, GenParams
from claimsqa.models.tokenizer import Tokenizer
from claimsqa.prompts import Prompts


def parse_summary(text: str) -> str:
    t = text.strip()
    if t.lower().startswith("summary:"):
        t = t[len("summary:"):].strip()
    return t


@dataclass
class CompressionResult:
    texts: list[str]
    ranks: list[int]
    events: list[dict] = field(default_factory=list)
    truncated: bool = False
    llm_calls: int = 0


class Compressor:
    def __init__(self, embedder: Embedder, generator: Generator, prompts: Prompts,
                 tokenizer: Tokenizer, cfg: CompressionConfig, seed: int = 42,
                 max_new_tokens: int = 512):
        self.embedder = embedder
        self.generator = generator
        self.prompts = prompts
        self.tok = tokenizer
        self.cfg = cfg
        self.seed = seed
        self.params = GenParams(max_new_tokens, 0.0, seed)

    def total(self, texts: list[str]) -> int:
        return sum(self.tok.count(t) for t in texts)

    def _clusters(self, texts: list[str], n: int) -> list[list[int]]:
        if n <= 1 or len(texts) <= 1:
            return [list(range(len(texts)))]
        from sklearn.cluster import KMeans
        emb = self.embedder.embed(texts)
        labels = KMeans(n_clusters=n, random_state=self.seed, n_init=10).fit(emb).labels_
        groups: dict[int, list[int]] = {}
        for i, lab in enumerate(labels):
            groups.setdefault(int(lab), []).append(i)
        return list(groups.values())

    def compress(self, texts: list[str], budget: int, ranks: list[int] | None = None,
                 label: str = "") -> CompressionResult:
        return self.compress_many([(texts, ranks, label)], budget)[0]

    def compress_many(self, jobs: list[tuple[list[str], list[int] | None, str]],
                      budget: int) -> list[CompressionResult]:
        """Compress several independent text lists at once. Each list goes through exactly the
        rounds it would on its own (same clusters, same prompts); the rounds of all lists share
        one LLM call, instead of one small call per list and round."""
        results = []
        for texts, ranks, _ in jobs:
            ranks = list(range(len(texts))) if ranks is None else list(ranks)
            results.append(CompressionResult(texts=list(texts), ranks=ranks))
        rounds = [0] * len(jobs)
        while True:
            active = [j for j, res in enumerate(results)
                      if res.texts and self.total(res.texts) > budget
                      and rounds[j] < self.cfg.max_rounds]
            if not active:
                break
            prompts: list[str] = []
            plan: list[tuple[int, int, list, int]] = []  # job, before, ordered, first prompt
            for j in active:
                res = results[j]
                rounds[j] += 1
                before = self.total(res.texts)
                n = min(max(2, math.ceil(before / self.cfg.tokens_per_cluster)), len(res.texts))
                clusters = self._clusters(res.texts, n)
                ordered = []
                for members in clusters:
                    members = sorted(members, key=lambda i: (res.ranks[i], i))
                    ordered.append((min(res.ranks[i] for i in members), members))
                ordered.sort(key=lambda x: x[0])
                plan.append((j, before, ordered, len(prompts)))
                prompts += [self.prompts.render("layerwise_summary", context_summaries="",
                                                claims="\n".join(res.texts[i] for i in members))
                            for _, members in ordered]
            outs = self.generator.generate(prompts, self.params)
            for j, before, ordered, start in plan:
                res = results[j]
                mine = outs[start:start + len(ordered)]
                res.llm_calls += len(ordered)
                res.texts = [parse_summary(o.text) for o in mine]
                res.ranks = [r for r, _ in ordered]
                res.events.append({"label": jobs[j][2], "round": rounds[j],
                                   "n_in": sum(len(m) for _, m in ordered),
                                   "n_clusters": len(ordered), "tokens_before": before,
                                   "tokens_after": self.total(res.texts)})
        return [self._fit(res, budget) for res in results]

    def _fit(self, res: CompressionResult, budget: int) -> CompressionResult:
        if self.total(res.texts) > budget:
            order = np.argsort(np.asarray(res.ranks), kind="stable")
            kept, kr, used = [], [], 0
            for i in order:
                n = self.tok.count(res.texts[i])
                if used + n <= budget:
                    kept.append(res.texts[i])
                    kr.append(res.ranks[i])
                    used += n
                else:
                    rest = budget - used
                    if rest > 0:
                        kept.append(self.tok.truncate(res.texts[i], rest))
                        kr.append(res.ranks[i])
                    break
            res.texts, res.ranks, res.truncated = kept, kr, True
        return res
