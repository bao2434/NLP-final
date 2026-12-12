"""Two-pass claim extraction (paper Prompts 1 and 2) with within-document deduplication."""

from __future__ import annotations

import re

from claimsqa.models.generator import Generator, GenParams
from claimsqa.prompts import Prompts, format_claim_lines
from claimsqa.records.schemas import Claim, RetrievedChunk

CLAIM_LINE = re.compile(r"^[ \t]*CLAIM[ \t]*:[ \t]*(.+)", re.M)
NO_ADDITIONAL = "NO_ADDITIONAL_CLAIMS"


def parse_claims(text: str) -> list[str]:
    return [m.group(1).strip() for m in CLAIM_LINE.finditer(text) if m.group(1).strip()]


def parse_additional(text: str) -> list[str]:
    claims = parse_claims(text)
    if not claims and NO_ADDITIONAL in text:
        return []
    return claims


def norm(s: str) -> str:
    return " ".join(s.lower().split())


class ClaimExtractor:
    def __init__(self, generator: Generator, prompts: Prompts, max_new_tokens: int = 1024,
                 seed: int = 42):
        self.generator = generator
        self.prompts = prompts
        self.params = GenParams(max_new_tokens, 0.0, seed)

    def extract(self, chunks: list[RetrievedChunk]) -> list[Claim]:
        seen_ids: set[str] = set()
        uniq: list[RetrievedChunk] = []
        for c in chunks:
            if c.chunk_id not in seen_ids:
                seen_ids.add(c.chunk_id)
                uniq.append(c)
        if not uniq:
            return []
        p1 = [self.prompts.render("claim_extract", text=c.text) for c in uniq]
        pass1 = [parse_claims(r.text) for r in self.generator.generate(p1, self.params)]
        p2 = [self.prompts.render("claim_verify", claims=format_claim_lines(cl), text=c.text)
              for c, cl in zip(uniq, pass1)]
        pass2 = [parse_additional(r.text) for r in self.generator.generate(p2, self.params)]

        doc_seen: dict[str, set[str]] = {}
        out: list[Claim] = []
        for c, cl1, cl2 in zip(uniq, pass1, pass2):
            seen = doc_seen.setdefault(c.doc_id, set())
            n = 0
            for text, pas in [(t, 1) for t in cl1] + [(t, 2) for t in cl2]:
                key = norm(text)
                if not key or key in seen:
                    continue
                seen.add(key)
                n += 1
                out.append(Claim(claim_id=f"{c.chunk_id}#c{n}", text=text,
                                 source_document_id=c.doc_id, retrieved_chunk_id=c.chunk_id,
                                 extraction_pass=pas))  # type: ignore[arg-type]
        return out
