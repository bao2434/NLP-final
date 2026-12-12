"""Constitution IV: gold labels are visible only to the loader and scoring."""
import ast
from pathlib import Path

from claimsqa.data.types import Question

SRC = Path(__file__).resolve().parents[2] / "src" / "claimsqa"
ALLOWED = {"eval/scoring.py", "data/datasets.py", "data/types.py"}


def test_question_has_no_answer():
    assert not {"answer", "answer_text", "gold"} & set(Question.model_fields)


def test_only_scoring_touches_gold():
    offenders = []
    for f in SRC.rglob("*.py"):
        rel = f.relative_to(SRC).as_posix()
        if rel in ALLOWED:
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            if {"GoldLabel", "gold", "load_gold"} & set(names):
                offenders.append(rel)
    assert not offenders, offenders


def test_report_uses_scoring_only():
    text = (SRC / "eval" / "report.py").read_text(encoding="utf-8")
    assert "GoldLabel" not in text and ".gold" not in text
