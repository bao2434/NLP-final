"""Secrets (Hugging Face token, GLKB API key) from Kaggle secrets or environment variables.

A secret is exposed to the rest of the code only through an environment variable, read at the
moment it is needed. Values are never logged, never put into configs (so config hashes do not
depend on them) and never written to manifests, records or any other output file.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def load_secret(env_var: str, secret_name: str | None, label: str,
                aliases: tuple[str, ...] = ()) -> str:
    """Make a secret available as `env_var`. Returns where it came from: 'env' (already set),
    'kaggle-secret', or 'none'."""
    for name in (env_var, *aliases):
        if os.environ.get(name):
            if name != env_var:
                os.environ[env_var] = os.environ[name]
            return "env"
    if not secret_name:
        return "none"
    try:
        from kaggle_secrets import UserSecretsClient  # only exists inside Kaggle notebooks
    except ImportError:
        return "none"
    try:
        value = UserSecretsClient().get_secret(secret_name)
    except Exception as e:  # secret missing or not attached to this notebook
        log.warning("Kaggle secret %r (%s) not available (%s). Attach it under Add-ons > Secrets.",
                    secret_name, label, type(e).__name__)
        return "none"
    if not value:
        return "none"
    os.environ[env_var] = value
    log.info("%s loaded from Kaggle secret %r", label, secret_name)
    return "kaggle-secret"


def redact(text: str, *env_vars: str) -> str:
    """Replace the values of the given secrets in `text` (e.g. an error message with a URL)."""
    for name in env_vars:
        value = os.environ.get(name)
        if value:
            text = text.replace(value, "***")
    return text
