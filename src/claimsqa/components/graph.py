"""Local claim graph: entities are nodes, each claim with a triple is one undirected edge
(parallel edges kept). Claims without a triple are excluded."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import networkx as nx

from claimsqa.records.schemas import Claim, Entity


@dataclass
class LocalGraph:
    g: nx.MultiGraph
    claims: dict[str, Claim]
    endpoints: dict[str, tuple[str, str]]
    entities: dict[str, Entity]  # entity_id -> Entity
    _by_entity: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for cid, (u, v) in self.endpoints.items():
            self._by_entity.setdefault(u, []).append(cid)
            if v != u:
                self._by_entity.setdefault(v, []).append(cid)

    @property
    def is_empty(self) -> bool:
        return not self.claims

    def claims_at(self, entity_id: str) -> list[str]:
        return self._by_entity.get(entity_id, [])

    def neighbors(self, claim_id: str) -> list[str]:
        """Claims sharing an endpoint entity with `claim_id` (excluding itself)."""
        u, v = self.endpoints[claim_id]
        out = {c for e in {u, v} for c in self.claims_at(e)}
        out.discard(claim_id)
        return sorted(out, key=lambda c: (-(self.claims[c].relevance or 0.0), c))

    def are_adjacent(self, a: str, b: str) -> bool:
        return bool(set(self.endpoints[a]) & set(self.endpoints[b]))

    def component_of(self, claim_id: str) -> list[str]:
        u, _ = self.endpoints[claim_id]
        nodes = nx.node_connected_component(self.g, u)
        return sorted(c for c, (a, _b) in self.endpoints.items() if a in nodes)

    def graph_hash(self) -> str:
        h = hashlib.sha256()
        for cid in sorted(self.endpoints):
            u, v = self.endpoints[cid]
            h.update(f"{cid}|{self.entities[u].canonical}|{self.entities[v].canonical}|"
                     f"{self.claims[cid].text}\n".encode())
        return h.hexdigest()

    def stats(self) -> dict:
        comps = [len([c for c, (a, _) in self.endpoints.items() if a in comp])
                 for comp in nx.connected_components(self.g)] if self.claims else []
        return {"n_entities": self.g.number_of_nodes(), "n_claim_edges": len(self.claims),
                "n_components": len(comps), "max_component_claims": max(comps, default=0)}

    def to_json(self) -> dict:
        return {"nodes": [{"entity_id": e.entity_id, "canonical": e.canonical,
                           "surface_forms": e.surface_forms, "is_numeric": e.is_numeric}
                          for e in sorted(self.entities.values(), key=lambda e: e.entity_id)],
                "edges": [{"claim_id": c, "u": u, "v": v,
                           "relevance": self.claims[c].relevance,
                           "doc_id": self.claims[c].source_document_id}
                          for c, (u, v) in sorted(self.endpoints.items())]}


def build_graph(claims: list[Claim], matcher) -> LocalGraph:
    with_triples = [c for c in claims if c.triple is not None]
    surfaces: list[str] = []
    for c in with_triples:
        surfaces += [c.triple.subject, c.triple.object]  # type: ignore[union-attr]
    mapping = matcher.match(surfaces) if surfaces else {}
    g = nx.MultiGraph()
    entities: dict[str, Entity] = {}
    endpoints: dict[str, tuple[str, str]] = {}
    for e in mapping.values():
        if e.entity_id not in entities:
            entities[e.entity_id] = e
            g.add_node(e.entity_id, canonical=e.canonical)
    for c in sorted(with_triples, key=lambda c: c.claim_id):
        u = mapping[c.triple.subject].entity_id  # type: ignore[union-attr]
        v = mapping[c.triple.object].entity_id  # type: ignore[union-attr]
        g.add_edge(u, v, key=c.claim_id, claim_id=c.claim_id, relevance=c.relevance,
                   doc_id=c.source_document_id)
        endpoints[c.claim_id] = (u, v)
    return LocalGraph(g=g, claims={c.claim_id: c for c in with_triples}, endpoints=endpoints,
                      entities=entities)
