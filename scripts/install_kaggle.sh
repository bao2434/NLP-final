#!/usr/bin/env bash
# Create (or reuse) the Python 3.11 environment claimsqa runs in on Kaggle.
#
# Kaggle's own Python (3.13 since late 2026) has no packages for the versions this project needs
# (vLLM 0.6.3 + torch 2.4, the last vLLM line that supports T4 GPUs, and spaCy 3.7 for SciSpaCy).
# So claimsqa never uses Kaggle's Python: it gets its own 3.11 environment in /tmp (outside
# /kaggle/working, so it does not count toward the 20 GB output), with the exact versions of
# requirements-kaggle.lock. The notebook then runs every command with /tmp/claimsqa-env/bin/python.
#
# Usage:  bash scripts/install_kaggle.sh [ENV_ARCHIVE]
#   ENV_ARCHIVE  optional claimsqa-env.tar.gz made by scripts/pack_env.sh (offline sessions)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ENV=/tmp/claimsqa-env
export UV_PYTHON_INSTALL_DIR=/tmp/claimsqa-python
export UV_CACHE_DIR=/tmp/uv-cache
export UV_LINK_MODE=copy        # NLTK (LlamaIndex) refuses hard-linked data files
ARCHIVE="${1:-}"

if [ -x "$ENV/bin/python" ]; then
  echo "environment already present: $ENV"
elif [ -n "$ARCHIVE" ] && [ -f "$ARCHIVE" ]; then
  echo "restoring environment from $ARCHIVE"
  tar -xzf "$ARCHIVE" -C /
else
  command -v uv >/dev/null 2>&1 || pip install -q uv
  uv python install 3.11
  uv venv "$ENV" --python 3.11
  uv pip install --python "$ENV/bin/python" -r "$HERE/requirements-kaggle.lock"
fi

# claimsqa itself: point the environment at this copy of the code (no build step, no pip needed)
SITE="$("$ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$HERE/src" > "$SITE/claimsqa.pth"

"$ENV/bin/python" - <<'PY'
import importlib, sys
mods = ["vllm", "lmformatenforcer", "sentence_transformers", "FlagEmbedding", "llama_index.core",
        "bm25s", "Stemmer", "faiss", "spacy", "scispacy", "claimsqa"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:  # noqa: BLE001
        bad.append(f"{m}: {type(e).__name__}: {e}")
try:
    import spacy
    spacy.load("en_core_sci_scibert")
except Exception as e:  # noqa: BLE001
    bad.append(f"en_core_sci_scibert: {e}")
import torch, transformers, vllm
n = torch.cuda.device_count()
print(f"python {sys.version.split()[0]} | torch {torch.__version__} cuda {torch.cuda.is_available()} "
      f"x{n} {[torch.cuda.get_device_name(i) for i in range(n)]} | transformers "
      f"{transformers.__version__} | vllm {vllm.__version__}")
if bad:
    print("IMPORT PROBLEMS:\n  " + "\n  ".join(bad))
    raise SystemExit(1)
print("all imports OK")
PY
