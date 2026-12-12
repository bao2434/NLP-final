#!/usr/bin/env bash
# Save the installed Python 3.11 environment as one archive, to publish as the dataset
# `claimsqa-env`. Sessions that attach it skip the download (~3-5 min) and can run with internet off.
# Run after scripts/install_kaggle.sh succeeded in a session with internet on.
# Usage:  bash scripts/pack_env.sh [OUT]      (default /kaggle/working/claimsqa-env.tar.gz)
set -euo pipefail
OUT="${1:-/kaggle/working/claimsqa-env.tar.gz}"
[ -x /tmp/claimsqa-env/bin/python ] || { echo "run scripts/install_kaggle.sh first"; exit 1; }
tar -czf "$OUT" -C / tmp/claimsqa-env tmp/claimsqa-python
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
