"""Single entry point: `main(argv)` for shell and notebook use (contracts/cli.md, FR-024a).

Exit codes: 0 complete, 1 other error, 2 invalid config/plan/hardware, 3 stopped by budget
(resumable), 4 PubMed probe failed.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from pathlib import Path

EXIT_OK, EXIT_ERROR, EXIT_CONFIG, EXIT_BUDGET, EXIT_PROBE = 0, 1, 2, 3, 4

_COMMAND_MODULES = ("run", "team", "pubmed", "prepare_data", "build_corpus", "methods",
                    "analysis")

log = logging.getLogger("claimsqa")


def _default_output_dir() -> str:
    return "/kaggle/working/runs" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "./runs"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="claimsqa", description=__doc__.splitlines()[0])
    p.add_argument("--output-dir", default=_default_output_dir(),
                   help="writable root for runs, cache, logs")
    p.add_argument("--data-dir", default="./data", help="read-only datasets, corpora, indexes")
    p.add_argument("--cache", default=None, help="cache directory of .jsonl files (default {output_dir}/cache)")
    p.add_argument("--plugins", default="", help="extra modules to import (comma-separated)")
    p.add_argument("--fake-rules", default=None, help=argparse.SUPPRESS)
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--glkb-secret", default="GLKB_API_KEY",
                   help="Kaggle secret holding the GLKB API key ('' = none)")
    p.add_argument("--models-dir", default=None,
                   help="folders with models saved by download-models (comma-separated; "
                        "default: search /kaggle/input)")
    p.add_argument("--hf-secret", default="HF_TOKEN",
                   help="Kaggle secret holding a Hugging Face token ('' = anonymous)")
    sub = p.add_subparsers(dest="command", required=True)
    for name in _COMMAND_MODULES:
        mod = importlib.import_module(f"claimsqa.cli_commands.{name}")
        mod.register(sub)
    return p


def _exit_code_for(exc: BaseException) -> int:
    from claimsqa.config.loader import ConfigError
    from claimsqa.methods import PluginError
    from claimsqa.models.vllm_backend import ModelLoadError
    from claimsqa.runner.hardware import HardwareMismatch
    from claimsqa.runner.workplan import PlanError

    if isinstance(exc, (ConfigError, PlanError, HardwareMismatch, PluginError, ModelLoadError)):
        return EXIT_CONFIG
    return EXIT_ERROR


def main(argv: list[str] | None = None) -> int:
    from_notebook = argv is not None
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy codepage
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        args = parser.parse_args(args_list)
    except SystemExit as e:  # argparse error or --help
        code = e.code if isinstance(e.code, int) else EXIT_CONFIG
        if from_notebook:
            return code
        raise
    from claimsqa.runner.logging_setup import setup_logging
    setup_logging(args.log_level, None)
    from claimsqa.runner.hf_auth import setup_hf_token
    setup_hf_token(args.hf_secret)
    from claimsqa.runner.secrets import load_secret
    load_secret("GLKB_API_KEY", args.glkb_secret, "GLKB API key")
    from claimsqa.models.local_models import set_search_dirs
    set_search_dirs([d for d in (args.models_dir or "").split(",") if d.strip()] or None)
    args.output_dir = str(Path(args.output_dir))
    if args.cache is None:
        args.cache = str(Path(args.output_dir) / "cache")
    try:
        from claimsqa.methods import load_plugins
        load_plugins([m for m in args.plugins.split(",") if m.strip()])
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        log.warning("interrupted; progress is saved, rerun to resume")
        return EXIT_BUDGET
    except Exception as e:
        code = _exit_code_for(e)
        log.error("%s: %s", type(e).__name__, e)
        if code == EXIT_ERROR:
            log.debug("traceback", exc_info=True)
        return code


if __name__ == "__main__":
    sys.exit(main())
