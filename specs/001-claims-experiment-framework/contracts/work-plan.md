# Contract: Team work plan (JSON)

A work plan tells one Kaggle account **what** to run (experiments, datasets) and **which portion**
(question shards). Four members each run their own plan; results are merged afterwards.

```bash
python -m claimsqa run --plan plans/member1.json          # runs every item, resumable
python -m claimsqa status --plan plans/member1.json       # progress per item/round
python -m claimsqa merge --plans plans/member*.json --inputs DIR1 DIR2 DIR3 DIR4 --out merged/
python -m claimsqa report --run-dir merged/<run_id>       # full report per experiment
python -m claimsqa plan-split --members 4 --out plans/    # (re)generate balanced plans
```

## Sharding rules (why the split looks the way it does)

1. **Shard by question, never by arm or ordering.** All arms and all option orderings of a question
   run on the same account. This keeps "all arms share identical retrieval" (constitution II,
   SC-004) and lets B2/P_0/P reuse the same cached claims and triples.
2. **Co-locate MMLU experiments.** Experiments 2–4 run on MMLU questions already processed by
   Experiment 1 on the same account, so they reuse its cache: Exp 2 reuses P contexts (only QA with
   2 extra models), Exp 3 reuses per-chunk claim/triple extraction (levels L1–L3 retrieve subsets of
   the L4 chunks for the same query), Exp 4 reuses per-root summaries (k=5 ⊂ k=10; only 5 extra
   roots for k=15). Splitting these experiments to another account would redo ~all extraction.
3. **Stable IDs, no shuffling.** Each question's ID is `{dataset}:{index:04d}`, its 0-based position
   in the pinned source file. An item selects questions either by `range: [start, end)` over those
   indices or by an explicit `ids` list. The resolved ID list is written in full into each run
   manifest and every record carries its `qid`; `merge` checks that shards are disjoint and cover
   the dataset, and a partial merge writes the covered ID list next to the report.
4. **Rounds by ordering.** With `schedule: "ordering_rounds"`, the runner completes ordering 0 for
   every item of the plan before starting ordering 1, and so on. After round 0 the team already has
   a complete single-order result for every experiment; rounds 1–4 add the paper's 5-order average.
5. **Identical environment.** Every plan pins the same `base_config`, `config_overrides`, and
   required input datasets. `merge` refuses runs whose config hash (excluding shard fields),
   prompt hashes or corpus hashes differ. Model revisions are not pinned; each run records the
   commit hash it loaded, and `merge` only warns (and the report notes it) if members differ.

## Schema

```json
{
  "plan_version": 1,
  "plan_id": "team4-v1",
  "member": "member1",
  "base_config": "configs/base.yaml",
  "config_overrides": {},
  "schedule": "ordering_rounds",
  "orderings": 5,
  "required_accelerator": "T4x2",
  "required_inputs": ["claimsqa-code", "claimsqa-data", "claimsqa-wheels"],
  "items": [
    {"experiment": "configs/experiments/exp1.yaml", "dataset": "medqa", "range": [0, 842]}
  ],
  "estimate": {"cost_units": 5894, "share": 0.25}
}
```

| Field | Rules |
|---|---|
| `plan_version` | `1` |
| `plan_id` | same for all members of one split; part of merge validation |
| `member` | unique within `plan_id`; written into every record (`member`) |
| `base_config`, `config_overrides` | identical across members (validated at merge) |
| `schedule` | `ordering_rounds` (default) or `item_order` |
| `orderings` | 1 or 5; identical across members |
| `required_accelerator` | `T4x2` (default) \| `T4` \| `P100` \| `any`; checked at start of every session; identical across members |
| `items[].experiment` | experiment config path |
| `items[].dataset` | one dataset that the experiment config includes |
| `items[].range` | half-open `[start, end)` of question indices in file order; `0 ≤ start < end ≤ N` |
| `items[].ids` | alternative to `range`: explicit list of qids (e.g. `["mmlu:0007", "mmlu:0042"]`) |
| `items[].subset` | alternative to `range`: path to a committed qid list file |

Exactly one of `range`, `ids`, `subset` per item.
| `estimate` | informational only |

Validation: items of one plan must not overlap for the same (experiment, dataset); `merge` checks
that, over all plans with one `plan_id`, every (experiment, dataset) is covered exactly once.

## Cost model used for balancing

Relative cost per work unit (one question × one ordering), in units of one claim+triple extraction
pass (paper Table 7: extraction ≈ 238 s of 285 s per question; summarization ≈ 40 s ≈ 0.17):

| Experiment | Per unit | Reasoning |
|---|---|---|
| Exp 1 (B0, B1, B2, P_0, P) | 1.40 | extraction 1.0 (shared) + P_0 summarization 0.17 + test summaries 0.02 + P summarization 0.17 + QA ≈ 0.04 |
| Exp 2 (co-located) | 0.04 | QA only for 2 extra models × {B0, P}; P context reused |
| Exp 3 (co-located) | 0.52 | graph + summarization for L1, L2, L3 (≈ 3 × 0.17); L4 = Exp 1; extraction cached |
| Exp 4 (co-located) | 0.09 | k=15 adds ≈ 5 roots (½ × 0.17); k=5, k=10 cached |

Per question with 5 orderings: MedQA / PubMedQA = 7.0; MMLU (all four experiments) = 10.25.
Totals: MedQA 1,273 × 7 = 8,911; PubMedQA 500 × 7 = 3,500; MMLU 1,089 × 10.25 = 11,162.25;
**total 23,573 → 5,893 per member**.

`plan-split` recomputes the split from measured per-stage times in a smoke report
(`--weights-from runs/smoke/report/report.json`) when available.

## Team split (`plans/team4-v1`)

| Member | Items | Questions | Cost units |
|---|---|---|---:|
| member1 | Exp 1 · MedQA [0, 842) | 842 | 5,894 |
| member2 | Exp 1 · MedQA [842, 1273) + Exp 1 · PubMedQA [0, 411) | 431 + 411 | 5,894 |
| member3 | Exp 1 · PubMedQA [411, 500) + Exp 1/2/3/4 · MMLU [0, 514) | 89 + 514 | 5,892 |
| member4 | Exp 1/2/3/4 · MMLU [514, 1089) | 575 | 5,894 |

Rough compute (paper hardware: 1 cost unit ≈ 238 s): ≈ 390 GPU-hours per member for all 5 rounds,
≈ 78 GPU-hours per member for round 0 (single ordering). Kaggle's weekly GPU quota is ~30 h, so
round 0 alone is ≈ 2–3 weeks per member; the smoke run's projection (quickstart §2) replaces this
estimate before launching.

## One-time shared preparation (before members start)

- One member (member1) runs `prepare-data` and `build-corpus`, publishes `claimsqa-data`, and shares
  it with the team; all members attach the same version (corpus hashes are checked at merge).
- Each member runs `prefetch-pubmed --plan plans/memberN.json` for their own shards only (PubMed
  results are only needed on the account that processes those questions). **These sessions need
  both GPU and internet**: building each query runs question rewriting and HyDE with the LLM. The
  GPU time is not wasted — the prepared queries are saved and reused by the later runs — but it
  counts against the member's weekly quota (roughly 2 short LLM calls per question × ordering).
- Each member runs the smoke config once to confirm their environment matches (`status` prints the
  environment fingerprint: package versions, model revisions, prompt hashes).
