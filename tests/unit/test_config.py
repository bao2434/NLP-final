import pytest

from claimsqa.config.loader import ConfigError, apply_set, deep_merge, load_config, validate_methods
from claimsqa.config.variants import context_signature, expand

from conftest import CONFIGS


def test_merge_and_overrides():
    cfg, h = load_config(CONFIGS / "experiments" / "exp1.yaml",
                         ["retrieval.per_source_k=5", "orderings=1"])
    assert cfg.retrieval.per_source_k == 5 and cfg.orderings == 1
    assert cfg.qa.max_context_tokens == 6000  # from base
    assert [a.name for a in cfg.arms] == ["B0", "B1", "B2", "P0", "P"]
    cfg2, h2 = load_config(CONFIGS / "experiments" / "exp1.yaml", ["orderings=1",
                                                                  "retrieval.per_source_k=5"])
    assert h == h2  # hash independent of override order


def test_deep_merge_and_set():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
    assert apply_set({}, "x.y=[1, 2]") == {"x": {"y": [1, 2]}}


@pytest.mark.parametrize("override", [
    "unknown_key=1", "orderings=3", "corpus_level=L9", "arms=[{name: A, method: x, settings: {k: 0}}]",
    "models.qa_models=[qwen3-8b]", "models.pipeline_llm=qwen3-8b", "datasets=[mmlu_val]",
    "arms=[{name: A, method: no_retrieval}, {name: A, method: no_retrieval}]",
])
def test_invalid(override):
    with pytest.raises(ConfigError):
        load_config(CONFIGS / "experiments" / "exp1.yaml", [override])


def test_mmlu_val_allowed_for_dev():
    cfg, _ = load_config(CONFIGS / "experiments" / "exp1.yaml",
                         ["datasets=[mmlu_val]", "purpose=dev"])
    assert cfg.datasets == ["mmlu_val"]


def test_unknown_method_lists_valid_names():
    cfg, _ = load_config(CONFIGS / "experiments" / "exp1.yaml",
                         ["arms=[{name: A, method: flat_ragg}]"])
    with pytest.raises(ConfigError, match="flat_rag"):
        validate_methods(cfg)


def test_bad_settings_rejected():
    cfg, _ = load_config(CONFIGS / "experiments" / "exp1.yaml",
                         ["arms=[{name: A, method: flat_rag, settings: {top_k: 3}}]"])
    with pytest.raises(ConfigError):
        validate_methods(cfg)


def test_variants_single_factor():
    for name, n in (("exp2", 2), ("exp3", 2), ("exp4", 2)):
        cfg, _ = load_config(CONFIGS / "experiments" / f"{name}.yaml")
        vs = expand(cfg)
        assert len(vs) == n
    cfg, _ = load_config(CONFIGS / "experiments" / "exp2.yaml")
    vs = expand(cfg)
    # Exp 2: the P context does not depend on the QA model
    p = cfg.arms[1]
    assert len({context_signature(v, p) for v in vs}) == 1
    cfg, _ = load_config(CONFIGS / "experiments" / "exp4.yaml")
    assert [v.config.arms[0].settings["k"] for v in expand(cfg)] == [10, 5]


def test_default_config_loads_from_any_cwd(tmp_path, monkeypatch):
    """build-corpus, prepare-data and download-models load this when --config is not given;
    base.yaml alone is not a complete config (Kaggle prepare session failure)."""
    from claimsqa.config.loader import load_default_config

    for cwd in (CONFIGS.parent, tmp_path):
        monkeypatch.chdir(cwd)
        cfg, _ = load_default_config()
        assert cfg.sample.sizes == {"medqa": 500, "mmlu": 500, "pubmedqa": 300}
        assert cfg.sample.take == {"medqa": 300, "mmlu": 300} and cfg.chunking.chunk_size == 1000
