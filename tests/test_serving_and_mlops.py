import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main
from mlops import retrain
from mlops.drift import check_feature_leakage_auc, detect_drift
from src.scoring import PolicyConfig, ScoringEngine
from tests.test_api import SLOPES, VALID

client = TestClient(main.app)


@pytest.fixture
def engine(monkeypatch, model_dir):
    e = ScoringEngine(policy=PolicyConfig(), slopes=SLOPES, model_dir=model_dir)
    monkeypatch.setattr(main.app.state, "engine", e)
    return e


def test_direct_and_http_parity(engine):
    assert client.post("/predict", json=VALID).json() == engine.score(VALID).model_dump(mode="json")


def test_predict_latency_p95(engine):
    times = []
    for _ in range(40):
        t = time.perf_counter()
        assert client.post("/predict", json=VALID).status_code == 200
        times.append((time.perf_counter() - t) * 1000)
    p95 = float(np.percentile(times, 95))
    print(f"\npredict_p95_ms={p95:.1f}")
    assert p95 <= 500


def test_checksum_mismatch_fails_closed(monkeypatch, model_dir):
    monkeypatch.setenv("ACDC_MODEL_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="checksum"):
        ScoringEngine(policy=PolicyConfig(), slopes={}, model_dir=model_dir)


def test_drift_detection():
    rng = np.random.default_rng(42)
    a = pd.DataFrame({"x": rng.normal(0, 1, 2000)})
    assert not detect_drift(a, a, ["x"])["drift_detected"]
    report = detect_drift(a, a + 2.0, ["x"])
    assert report["drift_detected"] and report["features"]["x"]["psi"] > 0.25


def test_leakage_flag():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 500)
    df = pd.DataFrame({"leak": y + rng.normal(0, 0.05, 500), "inverse": -y, "noise": rng.normal(size=500),
                       "cat_leak": np.where(y == 1, "a", "b"), "y": y})
    assert check_feature_leakage_auc(df, ["leak", "inverse", "noise", "cat_leak"], "y") == \
        ["leak", "inverse", "cat_leak"]


def test_season_weeks_and_no_positional_join():
    assert {retrain.season_of_week(w) for w in range(1, 53)} == {"A", "B", "C"}
    loans = pd.DataFrame({"Age": [30, 40]})
    assert retrain.add_transactions(loans, pd.DataFrame({"Farmer No.": [1], "Week1": [5]})) is loans


def test_time_split_keeps_farmers_apart():
    df = pd.DataFrame({"season": ["2023A"] * 4 + ["2023B"] * 4, "farmer_id": [1, 2, 3, 4, 1, 2, 5, 6]})
    train, test, method = retrain.split_data(df, np.random.default_rng(42))
    assert method == "time" and set(test.season) == {"2023B"}
    assert not set(train.farmer_id) & set(test.farmer_id)


def _live_hashes():
    paths = {n: retrain.API_DIR / n for n in retrain.ARTIFACTS}
    return {n: retrain.sha256(p) if p.is_file() else None for n, p in paths.items()}


def test_stage_approve_rollback(tmp_path):
    live = tmp_path / "api"
    live.mkdir()
    for n in retrain.ARTIFACTS:
        (live / n).write_bytes(f"old-{n}".encode("utf-8"))
    before = {n: retrain.sha256(live / n) for n in retrain.ARTIFACTS}
    real = _live_hashes()
    models = tmp_path / "models"
    retrain.stage({"m": 1}, {}, "bad", models, gate={"passed": False})
    with pytest.raises(RuntimeError, match="gate"):
        retrain.approve("bad", models, live)
    vdir = retrain.stage({"m": 2}, {}, "v1", models, gate={"passed": True})
    retrain.verify_version(vdir)
    assert {n: retrain.sha256(live / n) for n in retrain.ARTIFACTS} == before  # staging is inert

    retrain.main(["--approve", "v1", "--models-dir", str(models), "--live-dir", str(live)])
    assert retrain.sha256(live / "xgb_model.joblib") == retrain.sha256(vdir / "xgb_model.joblib")
    retrain.main(["--rollback", "--models-dir", str(models), "--live-dir", str(live)])
    assert {n: retrain.sha256(live / n) for n in retrain.ARTIFACTS} == before
    assert _live_hashes() == real


def test_tampered_version_rejected(tmp_path):
    vdir = retrain.stage({"m": 1}, {}, "v1", tmp_path, gate={"passed": True})
    (vdir / "xgb_model.joblib").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="checksum"):
        retrain.approve("v1", tmp_path, tmp_path)


def test_train_and_stage(tmp_path):
    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame({"Age": rng.integers(18, 70, n), "CreditScore": rng.integers(300, 850, n),
                       "Gender": rng.choice(["Male", "Female"], n), "LoanApproved": rng.integers(0, 2, n)})
    vdir, gate = retrain.train_and_stage(df, "LoanApproved", rng, tmp_path, tmp_path / "none", version="t1")
    assert retrain.verify_version(vdir)["split"] == "random_placeholder"
    assert set(gate["checks"]) == {"beats_baseline", "ece_ok", "fairness_ok", "no_leakage"}


def test_dashboard_has_no_applymap():
    src = (Path(__file__).resolve().parent.parent / "dashboard" / "app.py").read_text(encoding="utf-8")
    assert "applymap" not in src
