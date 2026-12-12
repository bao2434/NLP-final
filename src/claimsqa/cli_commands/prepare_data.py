"""`prepare-data`: MIRAGE benchmark.json (PubMedQA*, MedQA-US, MMLU-Med) and the MMLU validation
development set, checked against the expected counts (FR-001)."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

MIRAGE_URL = "https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/main/benchmark.json"
MMLU_MED_SUBJECTS = ("anatomy", "clinical_knowledge", "college_biology", "college_medicine",
                     "medical_genetics", "professional_medicine")


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("prepare-data", help="download/verify datasets into {data_dir}/datasets")
    p.add_argument("--benchmark", default=None, help="local benchmark.json (skip download)")
    p.add_argument("--skip-mmlu-val", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--config", default=None, help="config whose `sample` to write (default configs/experiments/exp1.yaml)")
    p.set_defaults(func=cmd_prepare)

    m = sub.add_parser("download-models",
                       help="save models to a folder to publish as a Kaggle dataset")
    m.add_argument("--models", default=None,
                   help="comma-separated registry names (default: every LLM, embedder, reranker)")
    m.add_argument("--out", default=None, help="default {output_dir}/models")
    m.add_argument("--config", default=None, help="config whose model_registry to use (default base)")
    m.set_defaults(func=cmd_download_models)


def download_mirage(target: Path) -> None:  # pragma: no cover - network
    import httpx

    with httpx.stream("GET", MIRAGE_URL, timeout=120, follow_redirects=True) as r:
        r.raise_for_status()
        tmp = target.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            for block in r.iter_bytes():
                f.write(block)
    tmp.replace(target)


def build_mmlu_val(target: Path) -> int:  # pragma: no cover - network
    from datasets import load_dataset

    items: dict[str, dict] = {}
    for subj in MMLU_MED_SUBJECTS:
        ds = load_dataset("cais/mmlu", subj, split="validation")
        for i, row in enumerate(ds):
            letters = "ABCD"
            items[f"{subj}-{i:04d}"] = {
                "question": row["question"],
                "options": {letters[j]: c for j, c in enumerate(row["choices"])},
                "answer": letters[int(row["answer"])], "topic": subj}
    target.write_text(json.dumps({"mmlu_val": items}, indent=1), encoding="utf-8")
    return len(items)


def cmd_prepare(args) -> int:
    from claimsqa.data.datasets import MIRAGE_FILE, MMLU_VAL_FILE, assert_counts, load_dataset

    ddir = Path(args.data_dir) / "datasets"
    ddir.mkdir(parents=True, exist_ok=True)
    bench = ddir / MIRAGE_FILE
    if not args.verify_only:
        if args.benchmark:
            shutil.copyfile(args.benchmark, bench)
        elif not bench.exists():
            log.info("downloading %s", MIRAGE_URL)
            download_mirage(bench)
        if not args.skip_mmlu_val and not (ddir / MMLU_VAL_FILE).exists():
            n = build_mmlu_val(ddir / MMLU_VAL_FILE)
            log.info("mmlu_val: %d questions", n)
    for name in ("pubmedqa", "medqa", "mmlu"):
        ds = load_dataset(name, args.data_dir)
        assert_counts(ds)
        print(f"{name}: {len(ds.questions)} questions, sha256 {ds.file_sha256[:12]}")
    if (ddir / MMLU_VAL_FILE).exists():
        ds = load_dataset("mmlu_val", args.data_dir)
        print(f"mmlu_val: {len(ds.questions)} questions (development only)")
    # stratified samples of the experiment design, written once so every member uses the same list
    from claimsqa.config.loader import load_default_config
    from claimsqa.data.sampling import write_sample
    cfg, _ = load_default_config(args.config)   # every experiment shares base.yaml's sample
    for name, n in cfg.sample.sizes.items():
        path, info = write_sample(name, args.data_dir, n, cfg.sample.seed)
        print(f"sample {name}: {info.get('n')} questions, strata {info.get('strata')} "
              f"{info.get('counts', '')} -> {path}")
        if name == "medqa" and info.get("strata") != "usmle_step":
            print("  WARNING: MedQA sampled without USMLE-step strata "
                  f"({info.get('medqa_steps', info.get('medqa_steps_matched'))}). Put the original "
                  "MedQA US test file under data/ (e.g. data/MedQA-textbooks/data_clean/questions/US/"
                  "4_options/) and run prepare-data again before any run.")
    return 0


KAGGLE_OUTPUT_LIMIT = 20 * 1024 ** 3


def cmd_download_models(args) -> int:  # pragma: no cover - network
    from claimsqa.config.loader import load_default_config
    from claimsqa.models.local_models import dir_size, download_model

    cfg, _ = load_default_config(args.config)
    reg = cfg.model_registry
    names = ([n.strip() for n in args.models.split(",") if n.strip()] if args.models else
             [n for n, s in reg.items() if s.backend != "fake" and s.kind != "ner"])
    unknown = [n for n in names if n not in reg]
    if unknown:
        from claimsqa.config.loader import ConfigError
        raise ConfigError(f"unknown models {unknown}; known: {sorted(reg)}")
    out = Path(args.out) if args.out else Path(args.output_dir) / "models"
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        spec = reg[n]
        print(f"downloading {n} ({spec.repo}) ...", flush=True)
        path = download_model(n, spec.repo, spec.revision, out)
        print(f"  {path}  {dir_size(path) / 1024 ** 3:.2f} GB")
    total = dir_size(out)
    print(f"total {total / 1024 ** 3:.2f} GB in {out}")
    if total > KAGGLE_OUTPUT_LIMIT * 0.95:
        print("WARNING: close to Kaggle's 20 GB output limit; download the models in several "
              "sessions with --models and publish each as its own dataset")
    return 0
