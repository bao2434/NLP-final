import json

from claimsqa.config.loader import load_config
from claimsqa.models import local_models
from claimsqa.models.local_models import MARKER, find_local, set_search_dirs
from claimsqa.models.registry import ModelHub, resolve_revision
from claimsqa.runner.cache import Cache

from conftest import CONFIGS


def _fake_download(root, name, repo, sha):
    d = root / "claimsqa-models" / name
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / MARKER).write_text(json.dumps({"name": name, "repo": repo, "revision": sha}))
    return d


def test_local_copy_used_without_changing_config(tmp_path):
    sha = "a" * 40
    d = _fake_download(tmp_path, "mistral-7b-instruct-v0.1",
                       "casperhansen/mistral-7b-instruct-v0.1-awq", sha)
    set_search_dirs([tmp_path])
    try:
        assert find_local("mistral-7b-instruct-v0.1") == d
        assert find_local("biomistral-7b") is None
        cfg, h = load_config(CONFIGS / "experiments" / "exp1.yaml")
        hub = ModelHub(cfg, Cache(None))
        spec = hub.spec_for("mistral-7b-instruct-v0.1")
        assert spec.local_path == str(d)
        assert resolve_revision(spec) == sha
        assert hub.spec_for("biomistral-7b").local_path is None
        # the experiment config (and its hash) is untouched
        assert load_config(CONFIGS / "experiments" / "exp1.yaml")[1] == h
        assert cfg.model_registry["mistral-7b-instruct-v0.1"].local_path is None
    finally:
        set_search_dirs(None)


def test_ignore_patterns_prefer_safetensors():
    assert "*.bin" in local_models._ignore_patterns(["model.safetensors", "pytorch_model.bin"])
    assert "*.bin" not in local_models._ignore_patterns(["pytorch_model.bin"])
