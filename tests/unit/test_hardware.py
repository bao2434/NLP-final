import pytest

from claimsqa.runner.hardware import HardwareInfo, HardwareMismatch, check, matches

T4X2 = HardwareInfo(["Tesla T4", "Tesla T4"])
P100 = HardwareInfo(["Tesla P100-PCIE-16GB"])


def test_matches():
    assert matches("T4x2", T4X2) and not matches("T4x2", HardwareInfo(["Tesla T4"]))
    assert matches("P100", P100) and not matches("T4", P100) and matches("any", HardwareInfo())


def test_check():
    assert check("T4x2", False, info=T4X2) == (T4X2, [])
    with pytest.raises(HardwareMismatch):
        check("T4x2", False, info=P100)
    _, dev = check("T4x2", True, info=P100)
    assert dev and "mismatch" in dev[0]
    assert check("T4x2", False, needs_gpu=False, info=HardwareInfo())[1] == []


def test_hf_token_from_env_and_missing_secret(monkeypatch):
    from claimsqa.runner.hf_auth import setup_hf_token

    monkeypatch.setenv("HF_TOKEN", "x")
    assert setup_hf_token() == "env"
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert setup_hf_token() == "none"  # no kaggle_secrets module outside Kaggle


def test_hf_token_from_kaggle_secret(monkeypatch):
    import os
    import sys
    import types

    from claimsqa.runner.hf_auth import setup_hf_token

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    mod = types.ModuleType("kaggle_secrets")

    class Client:
        def get_secret(self, name):
            assert name == "MY_HF"
            return "hf_secret_value"
    mod.UserSecretsClient = Client
    monkeypatch.setitem(sys.modules, "kaggle_secrets", mod)
    assert setup_hf_token("MY_HF") == "kaggle-secret"
    assert os.environ["HF_TOKEN"] == "hf_secret_value"
    monkeypatch.delenv("HF_TOKEN")


def test_glkb_key_from_kaggle_secret(monkeypatch):
    import os
    import sys
    import types

    from claimsqa.runner.secrets import load_secret

    monkeypatch.delenv("GLKB_API_KEY", raising=False)
    mod = types.ModuleType("kaggle_secrets")

    class Client:
        def get_secret(self, name):
            assert name == "GLKB_API_KEY"
            return "glkb_value"
    mod.UserSecretsClient = Client
    monkeypatch.setitem(sys.modules, "kaggle_secrets", mod)
    assert load_secret("GLKB_API_KEY", "GLKB_API_KEY", "GLKB API key") == "kaggle-secret"
    assert os.environ["GLKB_API_KEY"] == "glkb_value"
    monkeypatch.delenv("GLKB_API_KEY")
