import pytest

from claimsqa.corpora.chunking import chunk_document, clean, final_split, word_count


def test_clean_removes_control_chars():
    assert clean("a\x00b​c  d") .replace(" ", "") in ("abcd", "abc d".replace(" ", ""))


def test_final_split_respects_limit():
    text = " ".join(f"w{i}." for i in range(3000))
    parts = final_split(text, 1024)
    assert all(word_count(p) <= 1024 for p in parts) and len(parts) >= 3


def test_chunk_spans_map_back():
    text = "Insulin lowers glucose. " * 600
    for ctext, (s, e) in chunk_document(text):
        assert word_count(ctext) <= 1024
        assert 0 <= s <= e <= len(text)


def test_builtin_sentence_split_size_and_overlap():
    from claimsqa.corpora.chunking import sentence_split
    text = " ".join(f"Sentence {i} has five words." for i in range(1000))  # 5 words each
    parts = sentence_split(text, 1000, 200)
    assert all(word_count(p) <= 1000 for p in parts) and len(parts) >= 5
    a, b = parts[0].split(". "), parts[1].split(". ")
    assert a[-1].rstrip(".") in [x.rstrip(".") for x in b[:45]]  # ~200 words of overlap


def test_semantic_chunk_splits_at_topic_change():
    import numpy as np

    from claimsqa.corpora.chunking import semantic_chunk

    def embed(texts):  # topic A vs topic B sentences point in orthogonal directions
        return np.array([[1.0, 0.0] if "kidney" in t and "heart" not in t else
                         [0.0, 1.0] if "heart" in t and "kidney" not in t else [0.7, 0.7]
                         for t in texts])
    text = " ".join(["The kidney filters blood."] * 20 + ["The heart pumps blood."] * 20)
    parts = semantic_chunk(text, embed, 95, buffer_size=1)
    # as in LlamaIndex: the two boundary sentences (whose windows mix topics) form their own chunk
    assert len(parts) == 3 and "heart" not in parts[0] and "kidney" not in parts[2]


def test_llamaindex_splitter_matches_paper_sizes():
    import pytest
    pytest.importorskip("llama_index.core")
    from claimsqa.config.schema import ChunkingConfig
    from claimsqa.corpora.chunking import Chunker
    c = Chunker(ChunkingConfig())
    text = " ".join(f"Sentence {i} is about insulin and glucose in the liver." for i in range(800))
    parts = [t for t, _ in c.chunk(text, "sentence")]
    assert len(parts) > 3 and all(c.count(p) <= 1000 for p in parts)


def test_llamaindex_chunker_raises_nltk_regex_limit():
    """NLTK >= 3.10 limits each regex pass to 5 s; a whole textbook needs longer (Kaggle failure)."""
    pytest.importorskip("llama_index.core")
    redos = pytest.importorskip("nltk.redos")
    from claimsqa.config.schema import ChunkingConfig
    from claimsqa.corpora.chunking import NLTK_REGEX_TIMEOUT_S, Chunker

    old = redos.DEFAULT_TIMEOUT
    try:
        redos.DEFAULT_TIMEOUT = 5.0
        Chunker(ChunkingConfig())
        assert redos.DEFAULT_TIMEOUT == NLTK_REGEX_TIMEOUT_S
    finally:
        redos.DEFAULT_TIMEOUT = old
