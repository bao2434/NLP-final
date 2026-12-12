"""Hugging Face token from a Kaggle secret.

huggingface_hub, datasets, vLLM and sentence-transformers all read the `HF_TOKEN` environment
variable, so setting it once before any download authenticates every model and dataset download
(higher rate limits, gated repos). The token value is never logged or written to any output file.
"""

from __future__ import annotations

from claimsqa.runner.secrets import load_secret

DEFAULT_SECRET = "HF_TOKEN"


def setup_hf_token(secret_name: str = DEFAULT_SECRET) -> str:
    """Returns 'env', 'kaggle-secret' or 'none' (anonymous downloads)."""
    return load_secret("HF_TOKEN", secret_name, "Hugging Face token",
                       aliases=("HUGGING_FACE_HUB_TOKEN",))
