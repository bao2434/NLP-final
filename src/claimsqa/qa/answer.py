"""Shared final QA (paper Prompt 7) and answer extraction (Prompt 8 + JSON schema)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from claimsqa.models.generator import Generator, GenParams
from claimsqa.prompts import Prompts, format_letter_choices, format_options
from claimsqa.runner.timing import Timer


def extraction_schema(letters: list[str]) -> dict:
    return {"type": "object",
            "properties": {"answer": {"type": "string", "enum": [x.lower() for x in letters]}},
            "required": ["answer"]}


def build_qa_prompt(prompts: Prompts, qa_prompt: str, context: str, question: str,
                    options: dict[str, str]) -> str:
    if qa_prompt == "qa_no_context":
        return prompts.render("qa_no_context", question=question,
                              answer_choices=format_options(options))
    return prompts.render("qa", context_claims=context, question=question,
                          answer_choices=format_options(options))


_JSON_OBJ = re.compile(r"\{[^{}]*\}", re.S)


def parse_extraction(text: str, letters: list[str]) -> str | None:
    valid = {x.lower() for x in letters}
    for m in _JSON_OBJ.finditer(text or ""):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        ans = str(obj.get("answer", "")).strip().strip("()").lower() if isinstance(obj, dict) else ""
        if ans in valid:
            return ans.upper()
    return None


@dataclass
class QAResult:
    prompt: str
    raw_output: str
    extraction_raw: str
    parsed_option: str | None
    prompt_tokens: int
    tokens: dict[str, dict[str, int]] = field(default_factory=dict)
    latency: dict[str, float] = field(default_factory=dict)
    cached: list[str] = field(default_factory=list)


def answer_question(generator: Generator, prompts: Prompts, qa_prompt: str, context: str,
                    question: str, options: dict[str, str], max_new: dict[str, int],
                    seed: int) -> QAResult:
    return answer_questions(generator, prompts, [(qa_prompt, context)], question, options,
                            max_new, seed)[0]


def answer_questions(generator: Generator, prompts: Prompts, items: list[tuple[str, str]],
                     question: str, options: dict[str, str], max_new: dict[str, int],
                     seed: int) -> list[QAResult]:
    """Answer one question for several contexts (one per method) with two LLM calls: all final
    QA prompts together, then all extraction prompts together. Each prompt is exactly the one
    `answer_question` would send on its own. Latency per item is its share of the batch."""
    letters = list(options)
    qa_prompts = [build_qa_prompt(prompts, qp, ctx, question, options) for qp, ctx in items]
    timer = Timer()  # own timer: time spent queueing for a shared LLM batch is left out
    with timer("qa"):
        qas = generator.generate(qa_prompts, GenParams(max_new.get("qa", 512), 0.0, seed))
    qa_share = timer.stages["qa"] / max(1, len(qas))
    ext_prompts = [prompts.render("answer_extract", provided_answer=qa.text,
                                  answer_choices=format_letter_choices(letters)) for qa in qas]
    with timer("answer_extraction"):
        exs = generator.generate(ext_prompts, GenParams(max_new.get("extract", 16), 0.0, seed),
                                 json_schema=extraction_schema(letters))
    ex_share = timer.stages["answer_extraction"] / max(1, len(exs))
    out = []
    for prompt, qa, ex in zip(qa_prompts, qas, exs):
        t_qa = qa.seconds if qa.cached else qa_share
        t_ex = ex.seconds if ex.cached else ex_share
        cached = [s for s, r in (("qa", qa), ("answer_extraction", ex)) if r.cached]
        out.append(QAResult(prompt=prompt, raw_output=qa.text, extraction_raw=ex.text,
                            parsed_option=parse_extraction(ex.text, letters),
                            prompt_tokens=qa.n_in,
                            tokens={"qa": {"in": qa.n_in, "out": qa.n_out},
                                    "answer_extraction": {"in": ex.n_in, "out": ex.n_out}},
                            latency={"qa": round(t_qa, 6), "answer_extraction": round(t_ex, 6)},
                            cached=cached))
    return out
