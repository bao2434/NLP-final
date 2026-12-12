"""Shared fixtures: a tiny data directory (MIRAGE-format questions, built local corpora with the
fake embedder, a prefilled PubMed store) and helpers to call the CLI in-process."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CONFIGS = ROOT / "configs"


def build_fixture_data(dst: Path) -> Path:
    from claimsqa.corpora.indexes import build_source, write_manifest
    from claimsqa.corpora.levels import DENSE_SOURCES, LOCAL_SOURCES
    from claimsqa.corpora.sources import iter_documents
    from claimsqa.data.datasets import load_dataset
    from claimsqa.models.encoders import FakeEmbedder
    from claimsqa.retrieval.pubmed_store import PubMedStore

    shutil.copytree(FIXTURES / "data" / "datasets", dst / "datasets")
    from claimsqa.config.schema import ChunkingConfig
    from claimsqa.corpora.chunking import Chunker, chunking_hash

    emb = FakeEmbedder()
    chunking = ChunkingConfig(splitter="builtin")  # = the fake configs' chunking
    for src in LOCAL_SOURCES:
        build_source(src, iter_documents(src, FIXTURES / "data" / "raw"), dst / "corpora",
                     embed=emb.embed, dense=src in DENSE_SOURCES, chunker=Chunker(chunking))
    write_manifest(dst / "corpora")
    docs = json.loads((FIXTURES / "pubmed_docs.json").read_text(encoding="utf-8"))
    store = PubMedStore(dst / "pubmed_store.jsonl")
    for ds in ("pubmedqa", "medqa", "mmlu"):
        for q in load_dataset(ds, dst).questions:
            for o in range(5):
                store.put_pubmed(q.qid, o, "fixture", {"status": "ok", "docs": docs,
                                                       "chunking": chunking_hash(chunking)})
    return dst


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    return build_fixture_data(tmp_path_factory.mktemp("data"))


@pytest.fixture
def cli(data_dir, tmp_path):
    """Call `main` with fixture data and a fresh output directory; returns (code, out_dir)."""
    from claimsqa.cli import main

    out = tmp_path / "runs"

    def run(*args: str, output_dir: Path | None = None) -> int:
        return main(["--data-dir", str(data_dir), "--output-dir", str(output_dir or out),
                     "--fake-rules", str(FIXTURES / "fake_llm.yaml"), *args])

    run.out = out  # type: ignore[attr-defined]
    return run
