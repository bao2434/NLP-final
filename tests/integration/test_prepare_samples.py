import shutil

from claimsqa.cli import main
from claimsqa.data.sampling import sample_path


def test_prepare_data_writes_samples(data_dir, tmp_path, capsys, monkeypatch):
    import claimsqa.data.datasets as ds
    monkeypatch.setattr(ds, "assert_counts", lambda d: None)   # fixtures are tiny
    d = shutil.copytree(data_dir, tmp_path / "data")
    assert main(["--data-dir", str(d), "prepare-data", "--verify-only"]) == 0
    out = capsys.readouterr().out
    assert "sample mmlu" in out and "sample medqa" in out
    assert "WARNING: MedQA sampled without USMLE-step strata" in out   # fixture has no original file
    assert sample_path(d, "mmlu", 500, 2026).exists()
