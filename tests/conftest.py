"""Shared fixtures. On a fresh clone the gitignored api/*.joblib are absent, so stubs stand in:
the engine only loads and hashes the legacy artefacts, it never predicts with them."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pytest

ARTIFACTS = ("xgb_model.joblib", "metrics.joblib")


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    api = ROOT / "api"
    if all((api / n).is_file() for n in ARTIFACTS):
        return api
    stub = tmp_path_factory.mktemp("stub_model")
    for n in ARTIFACTS:
        joblib.dump({"stub": n}, stub / n)
    return stub
