"""Corpus source readers (paper App. A.1).

Raw documents live in `{raw_dir}/{source}/`:
* wiki_simple: `*.jsonl` with `id`, `title`, `content` (Simple English Wikipedia, HF
  wikimedia/wikipedia 20231101.simple via `build-corpus --download`).
* textbooks: the 18 English MedQA textbooks as `*.txt` (MedQA release, `data_clean/textbooks/en`),
  one document per book; chunked with SentenceSplitter(1000, 200) like the paper. They cannot be
  downloaded automatically (Google Drive); attach them as a dataset and pass
  `--input textbooks=/kaggle/input/...`.
* statpearls: MedRAG snippets `*.jsonl` (`id`, `title`, `contents`), made by corpora/statpearls.py
  from the NCBI StatPearls dump (`--download` streams it) or from a local .tar.gz / .nxml folder.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)

WIKI_HF = ("wikimedia/wikipedia", "20231101.simple")
MEDQA_TEXTBOOKS_HELP = (
    "The paper chunks the raw MedQA textbooks (18 English .txt files). Download the MedQA data "
    "(link in github.com/jind11/MedQA), take data_clean/textbooks/en/*.txt, attach them as a "
    "Kaggle dataset and run `build-corpus --input textbooks=<that folder>`.")


def _items(f: Path) -> Iterator[dict]:
    with open(f, encoding="utf-8") as fh:
        if f.suffix == ".json":
            items = json.load(fh)
            yield from (items if isinstance(items, list) else list(items.values()))
        else:
            yield from (json.loads(line) for line in fh if line.strip())


def iter_documents(source: str, raw_dir: str | Path,
                   root: str | Path | None = None) -> Iterator[tuple[str, str, str]]:
    """(doc_id, title, text) of one source. `root` overrides `{raw_dir}/{source}`."""
    root = Path(root) if root else Path(raw_dir) / source
    if not root.exists():
        hint = MEDQA_TEXTBOOKS_HELP if source == "textbooks" else (
            "run `build-corpus --download` or place the files there")
        raise FileNotFoundError(f"raw documents for {source!r} not found at {root}. {hint}")
    files = sorted(list(root.glob("*.jsonl")) + list(root.glob("*.json")) + list(root.glob("*.txt")))
    files = [f for f in files if not f.name.startswith("_")]
    if not files:
        raise FileNotFoundError(f"no .jsonl/.json/.txt files for {source!r} in {root}")
    for f in files:
        if f.suffix == ".txt":  # one whole document per file (MedQA textbooks)
            text = f.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                yield f.stem, f.stem.replace("_", " "), text
            continue
        for obj in _items(f):
            doc_id = str(obj.get("id") or obj.get("doc_id"))
            title = str(obj.get("title") or "")
            # MedRAG snippets: `contents` = title + content (what MedRAG indexes)
            text = str(obj.get("contents") or obj.get("content") or obj.get("text") or "")
            if text.strip():
                yield doc_id, title, text


TEXTBOOK_DIRS = ("data_clean/textbooks/en", "textbooks/en", "en")


def find_textbooks(path: str | Path) -> Path | None:
    """The folder of English MedQA textbooks inside `path`: the folder itself if it holds .txt
    files, else `data_clean/textbooks/en` (the MedQA release as unzipped) found up to two levels
    down (Kaggle mounts add a level). macOS `__MACOSX` copies are ignored."""
    path = Path(path)
    if not path.is_dir():
        return None
    if any(path.glob("*.txt")):
        return path
    for base in [path, *sorted(path.glob("*")), *sorted(path.glob("*/*"))]:
        if "__MACOSX" in base.parts or not base.is_dir():
            continue
        for rel in TEXTBOOK_DIRS:
            cand = base / rel
            if cand.is_dir() and any(cand.glob("*.txt")):
                return cand
    return None


def default_textbooks(data_dir: str | Path) -> Path | None:
    """MedQA textbooks without --input: {data_dir}/MedQA-textbooks, or any attached Kaggle dataset."""
    kaggle = Path("/kaggle/input")
    for cand in [Path(data_dir) / "MedQA-textbooks", Path(data_dir) / "raw" / "textbooks",
                 Path.cwd() / "data" / "MedQA-textbooks",  # code + data uploaded together
                 *sorted(kaggle.glob("*")), *sorted(kaggle.glob("*/*/data")),
                 *sorted(kaggle.glob("*/*/*/data"))]:
        found = find_textbooks(cand)
        if found is not None:
            return found
    return None


def prepare_input(source: str, path: str | Path, raw_dir: str | Path) -> Path:
    """Directory to read `source` from, given a user-supplied path (`--input SOURCE=PATH`)."""
    path = Path(path)
    if source == "textbooks":
        found = find_textbooks(path)
        if found is None:
            raise FileNotFoundError(f"no MedQA textbook .txt files in {path}. {MEDQA_TEXTBOOKS_HELP}")
        return found
    if source == "statpearls":
        has_snippets = path.is_dir() and any(path.glob("*.jsonl"))
        if not has_snippets:  # NCBI dump (.tar.gz or extracted .nxml) -> MedRAG snippets
            from claimsqa.corpora.statpearls import build_snippets
            out = Path(raw_dir) / "statpearls"
            build_snippets(path, out)
            return out
    return path


def download_source(source: str, raw_dir: str | Path) -> Path:  # pragma: no cover - network
    out = Path(raw_dir) / source
    out.mkdir(parents=True, exist_ok=True)
    if source == "textbooks":
        if any(out.glob("*.txt")):
            return out
        raise RuntimeError(MEDQA_TEXTBOOKS_HELP)
    if source == "statpearls":
        from claimsqa.corpora.statpearls import download_statpearls
        download_statpearls(out)
        return out
    if source != "wiki_simple":
        raise ValueError(f"unknown source {source!r}")
    from datasets import load_dataset

    target = out / "part-000.jsonl"
    if target.exists():
        return out
    repo, cfg = WIKI_HF
    ds = load_dataset(repo, cfg, split="train")
    tmp = target.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for i, row in enumerate(ds):
            fh.write(json.dumps({"id": str(row.get("id") or f"wiki-{i}"),
                                 "title": row.get("title", ""), "content": row.get("text", "")},
                                ensure_ascii=False) + "\n")
    tmp.replace(target)
    log.info("downloaded %s -> %s", source, target)
    return out
