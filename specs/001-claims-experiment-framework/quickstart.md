# Quickstart & Validation Guide

Validation scenarios proving the feature works. Interfaces: [contracts/cli.md](contracts/cli.md),
[contracts/method-plugin.md](contracts/method-plugin.md),
[contracts/experiment-config.md](contracts/experiment-config.md); entities:
[data-model.md](data-model.md).

## 0. Local (CPU) checks — no GPU, no network

```bash
pip install -e ".[dev]"
pytest tests/unit                 # deterministic components (constitution VII)
pytest tests/integration/test_smoke_fake.py   # every registered method, FakeGenerator, tiny corpus
python -m claimsqa list-methods   # shows no_retrieval, flat_rag, claim_rag, claims, example_top3_chunks
python -m claimsqa run --config configs/experiments/exp1.yaml --dry-run
```
Expected: all tests pass; dry run prints unit count (2,862 questions × 5 orderings ×
5 arms) and exits 0 without loading models.

## 1. One-time data preparation (Kaggle session with internet ON)

1. `main(["prepare-data"])` → asserts PubMedQA 500, MedQA 1,273, MMLU 1,089 (+ per-topic), MMLU-val 123.
2. `main(["build-corpus", "--sources", "wiki_simple,textbooks,statpearls", "--raw-dir", ...])`
   → writes `corpora/` + `corpus_manifest.json`. Save notebook output; publish as dataset
   `claimsqa-data`.
3. `main(["probe-pubmed"])` → exit 0 (validates GLKB route/schema; if 4, fix `pubmed.*` config).
4. `main(["prefetch-pubmed", "--config", "configs/experiments/exp1.yaml"])` across sessions →
   PubMed store in output; publish as dataset.

## 2. GPU smoke run (Kaggle T4×2)

```python
main(["--data-dir", "/kaggle/input/claimsqa-data", "--output-dir", "/kaggle/working/runs",
      "run", "--config", "configs/smoke.yaml"])   # 15 questions (5 per dataset), all arms, 1 ordering
main(["--output-dir", "/kaggle/working/runs", "report", "--run-id", "smoke"])
```
Expected (SC-002): completes end-to-end; `report/summary.md` lists accuracy + latency for B0, B1, B2,
P0, P, example_top3_chunks; manifest lists deviations (AWQ, authored prompts, Qwen3 no-thinking);
every record `status=done`. The report's **graph statistics** section shows, per arm, mean/max
component size, layers, Prompt 5 calls per unit, and a projected full-run GPU-hours estimate —
review it before launching full experiments (component-size risk in plan.md).

Prompt check: `pytest tests/unit/test_prompts.py` — paper prompt files match stored hashes and every
template renders with its placeholders (contracts/prompts.md).

## 3. Equality of shared inputs (SC-004)

`pytest tests/integration/test_arm_equality.py --run-id smoke` → for each (qid, ordering): all arms
share `retrieval_ref`; P0 and P artifacts have identical `claims` and `triples`.

## 4. Resume across sessions (SC-007)

1. `run --config exp1.yaml --time-budget 20` → exit code 3 after ~20 min.
2. Kill a second invocation mid-unit (interrupt kernel).
3. Save output; in a new session `run --config exp1.yaml --resume-from /kaggle/input/<prev>`.
Expected: `status` shows monotonically increasing counts; no duplicate keys
(`tests/integration/test_no_duplicates.py`); cached stages reported in `cache_hits`.

## 5. Partial report and trace (SC-003, SC-008, US4)

```bash
python -m claimsqa status --run-id exp1_overall-xxxx
python -m claimsqa report --run-id exp1_overall-xxxx --partial
python -m claimsqa trace --run-id exp1_overall-xxxx --qid mmlu:anatomy-0012 --arm P0
python -m claimsqa diff --run-id exp1_overall-xxxx --arm-a P0 --arm-b P
```
Expected: report labeled `partial n/N`, no model loaded; trace shows claim → document links.

## 6. Extensibility (US3, SC-005)

Copy `claimsqa/methods/example_top3_chunks.py` to `my_method.py`, change the registered name, add
an arm in a copy of `configs/smoke.yaml`. Run `git status` → only new files. Run smoke → new arm in
report. Misspell the method name → `run` exits 2 listing valid names before loading models.

## 7. Full experiments

`exp1.yaml` → `exp2.yaml` → `exp3.yaml` → `exp4.yaml`, each resumed with `--time-budget` per
session until `status` reports complete; then `report`. Exp 2–4 reuse cached extraction from Exp 1
where inputs match (L4, Mistral, same query).

## 8. Team plans (4 Kaggle accounts)

```bash
python -m claimsqa plan-split --members 4 --plan-id team4-v1 --out /tmp/plans   # must equal plans/
pytest tests/integration/test_team_plans.py
```
On Kaggle, each member sets `MEMBER = "memberN"` in the notebook and runs
`run --plan plans/memberN.json --time-budget 690 --resume-from …` each session. Finally one member
attaches the four output datasets and runs
`merge --plans plans/member*.json --inputs … --out merged/` then `report` per experiment.
Expected: merge passes validation; reports cover 100% of questions; per-record `member` field shows
the origin.
