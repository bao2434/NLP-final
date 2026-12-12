"""`build-corpus`: chunk local sources and build BM25 (+ dense for textbooks/StatPearls)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("build-corpus", help="build local corpus indexes into {data_dir}/corpora")
    p.add_argument("--sources", default="wiki_simple,textbooks,statpearls")
    p.add_argument("--raw-dir", default=None, help="default {data_dir}/raw")
    p.add_argument("--download", action="store_true",
                   help="download Simple Wikipedia (HF) and StatPearls (NCBI); textbooks need --input")
    p.add_argument("--input", action="append", default=[], metavar="SOURCE=PATH",
                   help="read a source from PATH: textbooks=<folder of MedQA .txt>, "
                        "statpearls=<.tar.gz | .nxml folder | MedRAG snippet folder>")
    p.add_argument("--config", default=None, help="config for the embedder (default base)")
    p.add_argument("--batch", type=int, default=256)
    p.set_defaults(func=cmd_build)


def cmd_build(args) -> int:
    from claimsqa.config.loader import load_default_config
    from claimsqa.corpora.chunking import Chunker
    from claimsqa.corpora.indexes import build_source, write_manifest
    from claimsqa.corpora.levels import DENSE_SOURCES
    from claimsqa.corpora.sources import (
        default_textbooks,
        download_source,
        iter_documents,
        prepare_input,
    )
    from claimsqa.models.registry import ModelHub
    from claimsqa.runner.cache import Cache

    raw = Path(args.raw_dir) if args.raw_dir else Path(args.data_dir) / "raw"
    out = Path(args.data_dir) / "corpora"
    cfg, _ = load_default_config(args.config)
    hub = ModelHub(cfg, Cache(None), args.fake_rules)  # no caching of corpus embeddings
    chunker = Chunker(cfg.chunking)
    inputs = dict(i.split("=", 1) for i in args.input)
    for src in [s.strip() for s in args.sources.split(",") if s.strip()]:
        root = None
        if src in inputs:
            root = prepare_input(src, inputs[src], raw)
        elif src == "textbooks":  # never downloadable: look for the MedQA release
            root = default_textbooks(args.data_dir)
            if root is None:
                raise FileNotFoundError(
                    "MedQA textbooks not found; pass --input textbooks=<folder>. "
                    "Looked in {data_dir}/MedQA-textbooks, {data_dir}/raw/textbooks, /kaggle/input")
            print(f"textbooks: {root} ({len(list(root.glob('*.txt')))} books)")
        elif args.download:
            download_source(src, raw)
        dense = src in DENSE_SOURCES
        meta = build_source(src, iter_documents(src, raw, root), out,
                            embed=(lambda t: hub.embedder().embed(t)) if dense else None,
                            dense=dense, chunker=chunker, batch=args.batch)
        print(f"{src}: {meta['n_docs']} docs, {meta['n_chunks']} chunks, bm25={meta['bm25_backend']}"
              f", dense={meta['dense_backend']}")
    write_manifest(out)
    return 0
