"""Query preparation (FR-006): question rewriting + HyDE (paper Prompt 3). Gold-free.

A saved PreparedQuery for (qid, ordering) is always reused (FR-007a); generation happens only
when none exists."""

from __future__ import annotations

import hashlib
import logging
import re

from claimsqa.models.generator import Generator, GenParams
from claimsqa.prompts import Prompts, format_options
from claimsqa.records.schemas import PreparedQuery
from claimsqa.retrieval.pubmed_store import PubMedStore

log = logging.getLogger(__name__)

_CHOICE_PATTERNS = (re.compile(r"\(([A-E])\)"), re.compile(r"\b(?:answer|option)\s*(?:is|:)?\s*"
                                                           r"\(?([A-E])\b", re.I),
                    re.compile(r"(?m)^\s*([A-E])[\.\):]"))


def parse_choice(text: str) -> str | None:
    for pat in _CHOICE_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


def first_paragraph(text: str) -> str:
    text = text.strip()
    para = re.split(r"\n\s*\n", text, maxsplit=1)[0].strip()
    return para or text


def query_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_prepared_batch(items: list[tuple[str, dict[str, str]]], generator: Generator,
                            prompts: Prompts, max_new: dict[str, int],
                            seed: int) -> list[PreparedQuery]:
    """Rewrite + HyDE for many (question, options) at once: two batched LLM calls."""
    if not items:
        return []
    opts = [format_options(o) for _, o in items]
    rw_prompts = [prompts.render("rewrite_question", question=q, answer_options=op)
                  for (q, _), op in zip(items, opts)]
    hy_prompts = [prompts.render("hyde", question=q, answer_options=op)
                  for (q, _), op in zip(items, opts)]
    rws = generator.generate(rw_prompts, GenParams(max_new.get("rewrite", 256), 0.0, seed))
    hys = generator.generate(hy_prompts, GenParams(max_new.get("hyde", 512), 0.0, seed))
    out = []
    for (q, _), op, rw, hy in zip(items, opts, rws, hys):
        rewritten = first_paragraph(rw.text) or q
        explanation = hy.text.strip()
        qtext = f"{rewritten}\n{op}\n{explanation}"
        out.append(PreparedQuery(rewritten_question=rewritten, hyde_choice=parse_choice(explanation),
                                 hyde_explanation=explanation, query_text=qtext,
                                 query_hash=query_hash(qtext)))
    return out


def generate_prepared(question_text: str, options: dict[str, str], generator: Generator,
                      prompts: Prompts, max_new: dict[str, int], seed: int) -> PreparedQuery:
    return generate_prepared_batch([(question_text, options)], generator, prompts, max_new,
                                   seed)[0]


def get_or_prepare(qid: str, ordering: int, question_text: str, options: dict[str, str],
                   store: PubMedStore, generator_factory, prompts: Prompts,
                   max_new: dict[str, int], seed: int) -> tuple[PreparedQuery, bool]:
    """Return (prepared_query, loaded_from_store). `generator_factory()` is only called when a
    query must be generated, so runs with prefetched queries never need the LLM for this."""
    pq = store.get_prepared(qid, ordering)
    if pq is not None:
        if query_hash(pq.query_text) != pq.query_hash:
            log.warning("query hash mismatch for %s/%d in PubMed store", qid, ordering)
        return pq, True
    pq = generate_prepared(question_text, options, generator_factory(), prompts, max_new, seed)
    store.put_prepared(qid, ordering, pq)
    return pq, False
