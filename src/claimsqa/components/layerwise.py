"""Per-root layerwise summarization (paper Definition 1, research R19).

For each root independently: layer i = claims exactly i hops from the root over the whole
reachable component (claim (u, v) is in layer min(d(u), d(v)) + 1; root = layer 0; self-loops are
ignored for layering). Outermost-layer claims keep their original text (no LLM call).
Summarization starts at the second-outermost layer and moves inward; each claim is summarized
once per root with Prompt 5 from the summaries of its adjacent claims in layer i+1, compressed
first if they exceed the trigger (2,000 tokens).
"""

from __future__ import annotations

import logging
import time
from collections import deque

from claimsqa.components.compression import Compressor, parse_summary
from claimsqa.components.graph import LocalGraph
from claimsqa.models.generator import Generator, GenParams
from claimsqa.models.tokenizer import Tokenizer
from claimsqa.prompts import Prompts, format_bullets
from claimsqa.records.schemas import RootSummary

log = logging.getLogger(__name__)


def claim_layers(graph: LocalGraph, root_id: str) -> list[list[str]]:
    ru, rv = graph.endpoints[root_id]
    dist = {ru: 0, rv: 0}
    q = deque([ru, rv] if ru != rv else [ru])
    while q:
        n = q.popleft()
        for m in graph.g.neighbors(n):
            if m not in dist:
                dist[m] = dist[n] + 1
                q.append(m)
    layers: dict[int, list[str]] = {0: [root_id]}
    for cid, (u, v) in graph.endpoints.items():
        if cid == root_id or u == v or u not in dist:
            continue
        layers.setdefault(min(dist[u], dist[v]) + 1, []).append(cid)
    depth = max(layers)
    key = lambda c: (-(graph.claims[c].relevance or 0.0), c)  # noqa: E731
    return [sorted(layers.get(i, []), key=key) for i in range(depth + 1)]


class LayerwiseSummarizer:
    def __init__(self, generator: Generator, prompts: Prompts, compressor: Compressor,
                 tokenizer: Tokenizer, trigger_tokens: int = 2000, max_new_tokens: int = 512,
                 seed: int = 42):
        self.generator = generator
        self.prompts = prompts
        self.compressor = compressor
        self.tok = tokenizer
        self.trigger = trigger_tokens
        self.params = GenParams(max_new_tokens, 0.0, seed)

    def summarize(self, graph: LocalGraph, root_id: str) -> RootSummary:
        return self.summarize_many(graph, [root_id])[0]

    def summarize_many(self, graph: LocalGraph, root_ids: list[str],
                       label: str = "") -> list[RootSummary]:
        """Summarize several roots at once. Each root is processed exactly as on its own (same
        layers, same prompts, inward order); the roots only advance in lockstep so that one LLM
        call carries the current layer of every root. Throughput on a T4 grows strongly with
        the batch size, so this is several times faster than one root after another."""
        t0 = time.perf_counter()
        st = []
        for r in root_ids:
            layers = claim_layers(graph, r)
            depth = len(layers) - 1
            st.append({"root": r, "layers": layers, "i": depth - 1, "events": [], "calls": 0,
                       "comp_calls": 0,
                       "summaries": {c: graph.claims[c].text for c in layers[depth]}})
        steps = max((s["i"] + 1 for s in st), default=0)
        todo = sum(len(x) for s in st for x in s["layers"][:-1])
        tag = f"{label}: " if label else ""
        if steps:
            log.info("%ssummarizing %d roots: %d claim summaries in %d steps (components %s "
                     "claims)", tag, len(st), todo, steps,
                     "/".join(str(sum(len(x) for x in s["layers"])) for s in st))
        step, done_n = 0, 0
        while True:
            active = [s for s in st if s["i"] >= 0]
            if not active:
                break
            owners: list[tuple[dict, str]] = []
            ctxs: list[list[str]] = []
            for s in active:
                i, layers, summaries = s["i"], s["layers"], s["summaries"]
                outer = layers[i + 1]
                pos = {x: n for n, x in enumerate(outer)}
                by_entity: dict[str, list[str]] = {}
                for c in outer:
                    for e in set(graph.endpoints[c]):
                        by_entity.setdefault(e, []).append(c)
                for c in layers[i]:
                    adj = sorted({x for e in set(graph.endpoints[c])
                                  for x in by_entity.get(e, [])}, key=pos.__getitem__)
                    owners.append((s, c))
                    ctxs.append([summaries[x] for x in adj])
                s["calls"] += len(layers[i])
            # contexts over the trigger are compressed first: all of this step's in one batch
            over = [n for n, ctx in enumerate(ctxs)
                    if ctx and sum(self.tok.count(t) for t in ctx) > self.trigger]
            if over:
                jobs = [(ctxs[n], None, f"layer{owners[n][0]['i']}:{owners[n][1]}") for n in over]
                for n, res in zip(over, self.compressor.compress_many(jobs, self.trigger)):
                    s, c = owners[n]
                    ctxs[n] = res.texts
                    s["comp_calls"] += res.llm_calls
                    s["events"] += [{**ev, "layer": s["i"], "claim_id": c} for ev in res.events]
            prompts = [self.prompts.render("layerwise_summary", context_summaries=format_bullets(ctx),
                                           claims=graph.claims[c].text)
                       for (s, c), ctx in zip(owners, ctxs)]
            outs = self.generator.generate(prompts, self.params) if prompts else []
            for (s, c), o in zip(owners, outs):
                s["summaries"][c] = parse_summary(o.text) or graph.claims[c].text
            for s in active:
                s["i"] -= 1
            step += 1
            done_n += len(prompts)
            comp = sum(r["comp_calls"] for r in st)
            log.info("%sstep %d/%d: %d summaries, %d contexts compressed | %d/%d done, "
                     "%d compression calls, %.0fs so far", tag, step, steps, len(prompts),
                     len(over), done_n, todo, comp, time.perf_counter() - t0)
        secs = round((time.perf_counter() - t0) / max(1, len(st)), 4)
        out = []
        for s in st:
            stats = {"component_claims": sum(len(x) for x in s["layers"]),
                     "n_layers": len(s["layers"]), "prompt5_calls": s["calls"],
                     "compression_calls": s["comp_calls"], "seconds": secs,
                     "batched_roots": len(st)}
            out.append(RootSummary(root_claim_id=s["root"], layers=s["layers"],
                                   node_summaries=s["summaries"], compression_events=s["events"],
                                   stats=stats, summary=s["summaries"][s["root"]]))
        return out
