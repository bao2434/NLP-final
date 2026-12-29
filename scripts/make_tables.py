"""Write the result tables of Exp 1-4 as CSV files in figures/ (for conversion to LaTeX).

    python scripts/make_tables.py

Exp 1-3: accuracy (% of questions answered correctly) in three versions, which differ only in how
answers that name no option letter are scored (answers naming one letter are scored with it):
  gemini     the option Gemini says the answer implies
  claude     the option Claude says the answer implies
  agreement  the option only when both judges give the same label
An answer that implies no option (or, in "agreement", one the judges disagree on) counts as wrong.
Inputs: results/rescored/rows.jsonl (from scripts/rescore_answers.py score).

Exp 4: mean seconds per question for every stage, in total, and the context-construction subtotal
(claim extraction to source attribution), per method and k, over the 100
questions (strict latency run). Input: results/exp4_roots-*/scored.jsonl.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"

VERSIONS = [("gemini", "correct_gemini"), ("claude", "correct_claude"), ("agreement", "correct_rescored")]
DATASETS = [("medqa", "MedQA"), ("pubmedqa", "PubMedQA"), ("mmlu", "MMLU")]
METHODS = ["B0", "B1", "B2", "P0", "P"]
STAGES = [("query_prep", "Query preparation (rewrite + HyDE)"), ("retrieval", "Retrieval"),
          ("claim_extraction", "Claim extraction"), ("relevance", "Claim relevance scoring"),
          ("triple_extraction", "Triple extraction"), ("graph", "Graph construction (entity matching)"),
          ("root_selection", "Root selection"), ("summarization", "Layerwise summarization"),
          ("final_compression", "Final compression"), ("attribution", "Source attribution"),
          ("qa", "Question answering"), ("answer_extraction", "Answer extraction")]


def pct(values: list[bool]) -> str:
    return f"{100 * sum(values) / len(values):.1f}"


def load_rows() -> list[dict]:
    path = RESULTS / "rescored" / "rows.jsonl"
    if not path.is_file():
        raise SystemExit("results/rescored/rows.jsonl not found: run scripts/rescore_answers.py score")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    missing = {v for _, v in VERSIONS} - set(rows[0])
    if missing:
        raise SystemExit(f"rows.jsonl lacks {sorted(missing)}: both judges' labels are needed")
    return rows


def write(name: str, header: list[str], body: list[list]) -> None:
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(body)
    print(f"wrote figures/{name} ({len(body)} rows)")


def group(rows, exp):
    g = defaultdict(list)
    for r in rows:
        if r["experiment"] == exp:
            g[(r["label"], r["dataset"])].append(r)
    return g


def exp1(rows) -> None:
    g = group(rows, "exp1_overall")
    header = ["Method"] + [f"{dn} {v.capitalize()}" for _, dn in DATASETS for v, _ in VERSIONS]
    body = []
    for m in METHODS:
        line = [m]
        for ds, _ in DATASETS:
            rs = g[(m, ds)]
            assert len(rs) == 300, (m, ds, len(rs))
            line += [pct([r[col] for r in rs]) for _, col in VERSIONS]
        body.append(line)
    write("exp1_accuracy.csv", header, body)


def exp2(rows) -> None:
    g = group(rows, "exp2_models")
    names = {"mistral-7b-instruct-v0.1": "Mistral-7B-Instruct-v0.1", "biomistral-7b": "BioMistral-7B"}
    body = []
    for model, shown in names.items():
        for m in ("P0", "P"):
            rs = g[(f"{m}[qa={model}]", "mmlu")]
            assert len(rs) == 300, (m, model, len(rs))
            body.append([shown, m] + [pct([r[col] for r in rs]) for _, col in VERSIONS])
    write("exp2_accuracy.csv", ["QA model", "Method"] + [v.capitalize() for v, _ in VERSIONS], body)


def exp3(rows) -> None:
    g = group(rows, "exp3_corpus")
    corpora = [("T", "Textbooks (T)"), ("TP", "Textbooks + PubMed (TP)")]
    body = []
    for c, shown in corpora:
        for m in ("P0", "P"):
            rs = g[(f"{m}[{c}]", "mmlu")]
            assert len(rs) == 300, (m, c, len(rs))
            body.append([shown, m] + [pct([r[col] for r in rs]) for _, col in VERSIONS])
    write("exp3_accuracy.csv", ["Corpus", "Method"] + [v.capitalize() for v, _ in VERSIONS], body)


def exp4() -> None:
    path = next(RESULTS.glob("exp4_roots-*/scored.jsonl"))
    by = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["status"] == "done":
            by[(r["arm"], r["variant"])].append(r["latency"])
    configs = [("P0", "k=10"), ("P0", "k=5"), ("P", "k=10"), ("P", "k=5")]
    for c in configs:
        assert len(by[c]) == 100, (c, len(by[c]))
    mean = lambda c, key: sum(x.get(key, 0.0) for x in by[c]) / len(by[c])
    body = [[shown] + [f"{mean(c, key):.1f}" for c in configs] for key, shown in STAGES]
    total = [f"{mean(c, 'end_to_end'):.1f}" for c in configs]
    # the stages add up to the end-to-end time of every question
    for c, t in zip(configs, total):
        assert abs(sum(mean(c, k) for k, _ in STAGES) - float(t)) < 0.1, c
    body.append(["Total (end to end)"] + total)
    # subtotal, not an extra stage: claim extraction ... source attribution (the method's own work,
    # without the shared query preparation and retrieval, and without answering)
    for c in configs:
        parts = sum(mean(c, k) for k, _ in STAGES[2:10])
        assert abs(parts - mean(c, "context_build")) < 0.1, c
    body.append(["Context construction (subtotal: claim extraction to source attribution)"]
                + [f"{mean(c, 'context_build'):.1f}" for c in configs])
    header = ["Stage"] + [f"{m} ({k.replace('=', ' = ')})" for m, k in configs]
    write("exp4_latency.csv", header, body)


def main() -> None:
    rows = load_rows()
    exp1(rows)
    exp2(rows)
    exp3(rows)
    exp4()


if __name__ == "__main__":
    main()
