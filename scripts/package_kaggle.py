"""Zip the code and data/ into one file to upload as a single Kaggle dataset.

    python scripts/package_kaggle.py              -> dist/claimsqa-kaggle.zip
    python scripts/package_kaggle.py --no-data    -> code only

Kaggle extracts an uploaded .zip and keeps its folders, so the dataset looks like the repository:
src/, configs/, plans/, ..., data/MedQA-textbooks/... Keep the dataset private (the textbooks and
the paper PDF are not ours to redistribute).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "configs", "plans", "subsets", "scripts", "notebooks", "tests", "docs",
           "pyproject.toml", "requirements-kaggle.txt", "requirements-kaggle.lock", "README.md"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", "__MACOSX", ".ipynb_checkpoints",
             "runs", "cache", "hf_cache", ".cache", "wheels", "dist", "build", ".venv", ".git"}
SKIP_FILES = {".DS_Store", "Thumbs.db"}
SKIP_SUFFIXES = {".pyc", ".tmp", ".sqlite"}


# Of the MedQA question files, only the US 4-option test file is used (USMLE step labels for the
# stratified MedQA sample, data/sampling.py); the rest (Mainland, Taiwan, train/dev) is ~130 MB.
QUESTIONS_DIR = ("data", "MedQA-textbooks", "data_clean", "questions")
QUESTIONS_KEEP = ("US", "4_options", "phrases_no_exclude_test.jsonl")


def wanted(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    n = len(QUESTIONS_DIR)
    if rel.parts[:n] == QUESTIONS_DIR and rel.parts[n:] != QUESTIONS_KEEP:
        return False
    return (not any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts)
            and p.name not in SKIP_FILES and p.suffix not in SKIP_SUFFIXES
            and not p.name.startswith("._"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "claimsqa-kaggle.zip"))
    ap.add_argument("--no-data", action="store_true", help="leave data/ out")
    args = ap.parse_args()
    roots = INCLUDE + ([] if args.no_data else ["data"])
    files = []
    for name in roots:
        p = ROOT / name
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(f for f in sorted(p.rglob("*")) if f.is_file() and wanted(f))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    size = sum(f.stat().st_size for f in files)
    print(f"{len(files)} files, {size / 1e6:.0f} MB uncompressed -> {out} "
          f"({out.stat().st_size / 1e6:.0f} MB)")
    for top in sorted({f.relative_to(ROOT).parts[0] for f in files}):
        n = sum(1 for f in files if f.relative_to(ROOT).parts[0] == top)
        print(f"  {top}: {n} files")


if __name__ == "__main__":
    main()
