"""Root (claim-of-interest) selection.

`topk` (P): the top-k claims by original relevance, used directly.
`paper` (P_0): top-k candidates -> Prompt 4 test summary per candidate (one-hop neighborhood)
-> rerank by test-summary relevance -> prune candidates that are one-hop neighbors of a
higher-ranked kept root -> NO refill (fewer than k roots may remain).
"""

from __future__ import annotations

from claimsqa.components.graph import LocalGraph
from claimsqa.components.relevance import Relevance
from claimsqa.models.generator import Generator, GenParams
from claimsqa.prompts import Prompts, format_bullets
from claimsqa.records.schemas import RootSelection


def top_candidates(graph: LocalGraph, k: int) -> list[str]:
    ranked = sorted(graph.claims, key=lambda c: (-(graph.claims[c].relevance or 0.0), c))
    return ranked[:k]


class TopKSelector:
    strategy = "topk"

    def __init__(self, k: int):
        self.k = k

    def select(self, graph: LocalGraph, question: str, relevance_query: str) -> RootSelection:
        cands = top_candidates(graph, self.k)
        flags = ["fewer_than_k_roots"] if len(cands) < self.k else []
        cand_info = [{"claim_id": c, "relevance": graph.claims[c].relevance} for c in cands]
        roots = [{"claim_id": c, "score": graph.claims[c].relevance, "rank": r}
                 for r, c in enumerate(cands, start=1)]
        return RootSelection(strategy="topk", k=self.k, candidates=cand_info, roots=roots,
                             flags=flags)


class PaperSelector:
    strategy = "paper"

    def __init__(self, k: int, generator: Generator, prompts: Prompts, relevance: Relevance,
                 test_summary: bool = True, prune_overlap: bool = True,
                 max_new_tokens: int = 512, seed: int = 42):
        self.k = k
        self.generator = generator
        self.prompts = prompts
        self.relevance = relevance
        self.test_summary = test_summary
        self.prune_overlap = prune_overlap
        self.params = GenParams(max_new_tokens, 0.0, seed)

    def select(self, graph: LocalGraph, question: str, relevance_query: str) -> RootSelection:
        cands = top_candidates(graph, self.k)
        cand_info = [{"claim_id": c, "relevance": graph.claims[c].relevance} for c in cands]
        tests: list[dict] = []
        if self.test_summary and cands:
            prompts = []
            for c in cands:
                ctx: list[str] = []
                seen: set[str] = set()
                for n in graph.neighbors(c):
                    t = graph.claims[n].text
                    if t not in seen:
                        seen.add(t)
                        ctx.append(t)
                prompts.append(self.prompts.render("claim_of_interest", question=question,
                                                   claim=graph.claims[c].text,
                                                   unique_contexts=format_bullets(ctx)))
            outs = self.generator.generate(prompts, self.params)
            summaries = [o.text.strip() for o in outs]
            scores = self.relevance.score_texts(relevance_query, summaries)
            tests = [{"claim_id": c, "summary": s, "rerank_score": sc}
                     for c, s, sc in zip(cands, summaries, scores)]
            order = [t["claim_id"] for t in sorted(
                tests, key=lambda t: (-t["rerank_score"], cands.index(t["claim_id"])))]
            score_of = {t["claim_id"]: t["rerank_score"] for t in tests}
        else:
            order = list(cands)
            score_of = {c: graph.claims[c].relevance for c in cands}
        kept: list[str] = []
        pruned: list[str] = []
        for c in order:
            if self.prune_overlap and any(graph.are_adjacent(c, r) for r in kept):
                pruned.append(c)
            else:
                kept.append(c)
        flags = ["fewer_than_k_roots"] if len(kept) < self.k else []
        roots = [{"claim_id": c, "score": score_of[c], "rank": r}
                 for r, c in enumerate(kept, start=1)]
        return RootSelection(strategy="paper", k=self.k, candidates=cand_info,
                             test_summaries=tests, pruned=pruned, roots=roots, flags=flags)
