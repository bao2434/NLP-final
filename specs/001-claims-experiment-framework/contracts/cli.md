# Contract: Command-line interface

Entry point: `claimsqa.cli:main(argv: list[str] | None = None) -> int`.
Same behavior from a shell (`python -m claimsqa ...`) and from a notebook
(`from claimsqa.cli import main; main(["run", "--config", ...])`). Returns an exit code; never
calls `sys.exit` when `argv` is passed explicitly. Logs to stderr and `{output_dir}/logs/`.

## Global options

| Option | Default | Meaning |
|---|---|---|
| `--output-dir PATH` | `./runs` (Kaggle: `/kaggle/working/runs`) | writable root for runs, cache, logs |
| `--data-dir PATH` | `./data` | read-only datasets, corpora, indexes |
| `--cache PATH` | `{output_dir}/cache/` | shared LLM/stage cache (directory of `{stage}.jsonl` files) |
| `--plugins MOD[,MOD]` | none | extra modules to import for method/model registration |
| `--log-level` | `INFO` | |

## Subcommands

### `run`
Run (or resume) an experiment.

| Option | Meaning |
|---|---|
| `--config PATH` (required) | experiment YAML (e.g. `configs/experiments/exp1.yaml`) |
| `--set KEY=VALUE` (repeatable) | override any config field (dotted path) |
| `--run-id ID` | default: `{experiment}-{config_hash[:8]}`; same ID ⇒ resume |
| `--datasets a,b` | restrict datasets |
| `--subset PATH` | question-ID list file (default: full datasets) |
| `--arms a,b` | restrict arms |
| `--resume-from PATH` | copy a previous output (read-only Kaggle input) into `--output-dir` first |
| `--max-units N` / `--time-budget MIN` | stop cleanly after N units or minutes (session-safe) |
| `--units-per-batch N` | cross-unit batching of extraction stages (default 1) |
| `--phase context\|answer\|all` | default `all` |
| `--retry-failed` | retry units with `failed_retrieval` |
| `--dry-run` | validate config, list units, load no model |

Exit codes: `0` complete, `3` stopped by budget (resumable), `2` invalid config, `4` PubMed probe
failed, `1` other error.

`run --plan PATH` (alternative to `--config`): runs every item of a work plan
(contracts/work-plan.md) in ordering rounds; all other `run` options (`--time-budget`,
`--resume-from`, `--max-units`, `--phase`) apply. `--config` and `--plan` are mutually exclusive.

### `plan-split`
`--members N --plan-id ID --out DIR [--weights-from REPORT_JSON] [--experiments exp1,exp2,exp3,exp4]`
→ writes `DIR/member1.json … memberN.json` balanced by the cost model; prints the cost table.

### `merge`
`--plans P1 … PN --inputs D1 … DN --out DIR` → validates (same plan_id, disjoint and complete
shards, identical config hash without shard fields, prompt hashes, corpus hashes,
no duplicate record keys; differing recorded model revisions only produce a warning, repeated in
the report) and writes one merged run directory per experiment; exit 2 with a list of
problems otherwise. Partial merges allowed with `--partial` (coverage reported).

### `status`
`--run-id ID` → prints per arm/variant/dataset: done, failed, remaining; no model loaded.

### `report`
`--run-id ID [--partial]` → writes `{run}/report/` (`summary.md`, `accuracy.csv`, `latency.csv`,
`winloss_{a}_vs_{b}.csv`, `p0_vs_p.csv`, `report.json`). Fails on incomplete runs unless `--partial`.
`report.json` and the header of `summary.md` carry provenance from the manifest (config hash, model
ids and loaded revisions, corpus/index versions, seeds, orderings, question-ID list path and hash)
and the result of the shared-retrieval check (every arm of a unit uses the same `retrieval_ref`);
a failed check stops the report with an error (constitution Gate 2).

### `trace`
`--run-id ID --qid QID [--ordering i] [--arm A]` → human-readable trace (Markdown) of every stage.

### `diff`
`--run-id ID --arm-a A --arm-b B [--dataset D]` → question IDs where exactly one arm is correct.

### `list-methods`
Prints registered methods with their settings schema (JSON) — includes plugin methods.

### `build-corpus`
`--sources wiki_simple,textbooks,statpearls --raw-dir PATH` → chunks + BM25 + FAISS indexes into
`--data-dir/corpora/`, writes `corpus_manifest.json` with content hashes.

### `prefetch-pubmed`
`--config PATH [--subset PATH]` → runs query preparation and PubMed/PMC fetch for all units;
stores results; no QA. Requires internet.

### `probe-pubmed`
One live request to each PubMed service; validates response schema; exit 0/4.

### `prepare-data`
Downloads/validates MIRAGE + MMLU validation into `--data-dir/datasets/`; asserts counts.

## Notebook usage (Kaggle)

```python
import shutil, subprocess, sys
shutil.copytree("/kaggle/input/claimsqa-code", "/kaggle/working/claimsqa", dirs_exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/kaggle/working/claimsqa"])
from claimsqa.cli import main
main(["--data-dir", "/kaggle/input/claimsqa-data", "--output-dir", "/kaggle/working/runs",
      "run", "--config", "configs/experiments/exp1.yaml",
      "--resume-from", "/kaggle/input/claimsqa-runs-prev", "--time-budget", "690"])
```
