"""Models saved once and attached as Kaggle datasets, so sessions load from disk instead of the Hub.

`download-models` writes one folder per model:
    {out}/{model name}/...model files...
    {out}/{model name}/claimsqa_model.json   {"name", "repo", "revision" (commit hash), "files", ...}
At run time every folder containing a `claimsqa_model.json` under the search directories (default:
anything under /kaggle/input) is used in place of a Hub download. The experiment config is NOT
changed, so config hashes stay identical with and without local copies; the recorded revision is
the commit hash written at download time.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

MARKER = "claimsqa_model.json"
KAGGLE_INPUT = Path("/kaggle/input")
# Formats never loaded by vLLM / sentence-transformers / FlagEmbedding here.
ALWAYS_SKIP = ["*.h5", "*.msgpack", "*.ot", "*.onnx", "onnx/*", "openvino/*", "*.gguf",
               "*.tflite", "coreml/*", "*.mlmodel"]

_search_dirs: list[Path] | None = None
_found: dict[str, Path] | None = None


def set_search_dirs(dirs: list[str | Path] | None) -> None:
    """Explicit directories (CLI --models-dir); None = auto-detect under /kaggle/input."""
    global _search_dirs, _found
    _search_dirs = [Path(d) for d in dirs] if dirs else None
    _found = None


def _scan() -> dict[str, Path]:
    roots = _search_dirs if _search_dirs is not None else (
        [KAGGLE_INPUT] if KAGGLE_INPUT.exists() else [])
    found: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        # the root itself, a model folder inside it, or one/two levels deeper (Kaggle mounts)
        for pattern in (MARKER, f"*/{MARKER}", f"*/*/{MARKER}", f"*/*/*/{MARKER}"):
            for marker in sorted(root.glob(pattern)):
                try:
                    name = json.loads(marker.read_text(encoding="utf-8"))["name"]
                except Exception:
                    continue
                found.setdefault(name, marker.parent)
    if found:
        log.info("local model copies: %s", ", ".join(f"{k} -> {v}" for k, v in found.items()))
    return found


def find_local(name: str) -> Path | None:
    global _found
    if _found is None:
        _found = _scan()
    return _found.get(name)


def local_info(path: str | Path) -> dict | None:
    marker = Path(path) / MARKER
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    return None


def _ignore_patterns(files: list[str]) -> list[str]:
    ignore = list(ALWAYS_SKIP)
    if any(f.endswith(".safetensors") for f in files):  # weights twice: keep safetensors only
        ignore += ["*.bin", "*.pt", "*.pth"]
    return ignore


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def download_model(name: str, repo: str, revision: str | None, out_dir: str | Path) -> Path:
    """Download one model into {out_dir}/{name} (skips if already complete)."""
    from huggingface_hub import HfApi, snapshot_download

    target = Path(out_dir) / name
    if (target / MARKER).exists():
        log.info("%s already downloaded at %s", name, target)
        return target
    info = HfApi().model_info(repo, revision=revision, files_metadata=False)
    files = [s.rfilename for s in (info.siblings or [])]
    snapshot_download(repo, revision=info.sha, local_dir=str(target),
                      ignore_patterns=_ignore_patterns(files))
    meta = {"name": name, "repo": repo, "revision": info.sha, "requested_revision": revision,
            "files": sorted(str(f.relative_to(target)).replace(os.sep, "/")
                            for f in target.rglob("*") if f.is_file()
                            and ".cache" not in f.parts),
            "size_bytes": dir_size(target)}
    (target / MARKER).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cache_dir = target / ".cache"  # huggingface_hub bookkeeping; not needed at load time
    if cache_dir.exists():
        import shutil
        shutil.rmtree(cache_dir, ignore_errors=True)
    return target
