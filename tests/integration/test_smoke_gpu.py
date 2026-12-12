"""GPU smoke run on Kaggle (T112): `pytest -m gpu tests/integration/test_smoke_gpu.py` with the
data directory and corpora attached. No time limit."""
import os
from pathlib import Path

import pytest

from claimsqa.records.store import RecordStore

from conftest import ROOT

pytestmark = pytest.mark.gpu


def test_smoke_real_models(tmp_path):
    from claimsqa.cli import main

    data = os.environ.get("CLAIMSQA_DATA_DIR", "/kaggle/input/claimsqa-data")
    out = Path(os.environ.get("CLAIMSQA_OUTPUT_DIR", tmp_path))
    code = main(["--data-dir", data, "--output-dir", str(out), "run", "--config",
                 str(ROOT / "configs" / "smoke.yaml"), "--run-id", "smoke-gpu",
                 "--time-budget", "100000"])
    assert code == 0
    recs = list(RecordStore(out / "smoke-gpu").iter_records())
    arms = {r.arm for r in recs}
    assert arms == {"B0", "B1", "B2", "P0", "P", "X3"}
    assert len(recs) == 15 * len(arms)
    assert main(["--data-dir", data, "--output-dir", str(out), "report", "--run-id",
                 "smoke-gpu"]) == 0
