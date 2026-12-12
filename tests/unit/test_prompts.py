import json

import pytest

from claimsqa.prompts import (
    AUTHORED_PROMPTS,
    PAPER_PROMPTS,
    PROMPT_NAMES,
    all_hashes,
    format_letter_choices,
    format_options,
    load,
    render,
)

from conftest import FIXTURES


def test_all_present_and_paper_hashes_unchanged():
    assert set(PAPER_PROMPTS) | set(AUTHORED_PROMPTS) <= set(PROMPT_NAMES)
    stored = json.loads((FIXTURES / "prompt_hashes.json").read_text())
    h = all_hashes("v1")
    for name in PAPER_PROMPTS:
        assert h[name] == stored[name], f"paper prompt {name} changed"


def test_strict_render():
    for name in PROMPT_NAMES:
        t = load(name)
        out = t.render(**{p: f"<{p}>" for p in t.placeholders})
        for p in t.placeholders:
            assert f"<{p}>" in out
        if t.placeholders:
            with pytest.raises(KeyError):
                t.render()


def test_no_context_prompt_has_no_contexts_line():
    out = render("qa_no_context", question="Q", answer_choices="A. x")
    assert "Contexts:" not in out
    assert "Contexts:" in render("qa", context_claims="c", question="Q", answer_choices="A. x")


def test_formatters():
    assert format_options({"A": "x", "B": "y"}) == "A. x\nB. y"
    assert format_letter_choices("ABCD") == "(A), (B), (C), or (D)"
