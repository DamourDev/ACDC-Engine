"""Phase 3A: training contract, splits, gates, pickle-free bundle and serving. Data lives in tmp_path only."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config as C
from src import train as T
from src.scoring import PolicyConfig, ScoringEngine

SEASONS = dict(train_seasons=["2021/22-A"], cal_seasons=["2022/23-A"], test_seasons=["2023/24-A"])
HOLDOUT = ["Bugesera"]
POLICY = dict(margin=1.0, loss=1.0, med_cutoff=0.8, churn_cutoff=0.5)
SLOPES = {"Gasabo": 12.0}
PROFILE = {"Gender": "Male", "Education": "High School", "EmploymentType": "Self-Employed", "District": "Gasabo",
           "CreditScore": 650, "CoPayment_Days": 12, "Age": 34, "Income": 150000, "LoanAmount": 500000,
           "YearsExperience": 5, "SeasonA_Transactions": 120}


def make_extract(n=300, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for year, season in ((2021, "2021/22-A"), (2022, "2022/23-A"), (2023, "2023/24-A")):
        score = rng.uniform(300, 850, n)
        delay = rng.uniform(0, 90, n)
        frames.append(pd.DataFrame({
            "farmer_id": [f"F{year}-{i}" for i in range(n)], "season": season,
            "district": rng.choice(["Gasabo", "Huye", "Musanze", "Bugesera"], n),
            "as_of_date": f"{year}-09-01", "available_at": f"{year}-08-01",
            "default_gt90": (rng.random(n) < 0.1 + 0.4 * delay / 90).astype(int),
            "churn_next_season": (rng.random(n) < 0.1 + 0.4 * (850 - score) / 550).astype(int),
            "gender": rng.choice(["Male", "Female"], n), "slope_deg": rng.uniform(0, 40, n),
            "CreditScore": score, "CoPayment_Days": delay, "Education": rng.choice(list(C.EDUCATION_LEVELS), n),
        }))
    return pd.concat(frames, ignore_index=True)


def snapshot():
    return {p: p.stat().st_mtime_ns for d in ("api", "models") for p in (C.ROOT / d).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


@pytest.fixture(scope="module", autouse=True)
def repo_artifacts_untouched():
    before = snapshot()
    yield
    assert snapshot() == before


@pytest.fixture(autouse=True)
def no_bundle_env(monkeypatch):
    for name in ("ACDC_MODEL_BUNDLE_DIR", "ACDC_BUNDLE_MANIFEST_SHA256"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("bundle") / "v1"
    return out, T.train_bundle(make_extract(), out, holdout_districts=HOLDOUT, **SEASONS, **POLICY)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.drop(columns="default_gt90"), "missing required"),
    (lambda d: d.assign(district="Atlantis"), "unmapped"),
    (lambda d: d.assign(default_gt90=2), "invalid label"),
    (lambda d: d.assign(churn_next_season=np.nan), "invalid label"),
    (lambda d: d.assign(as_of_date="2999-01-01"), "future"),
    (lambda d: d.assign(available_at="2025-01-01"), "leakage gate"),
])
def test_contract_rejects(mutate, match):
    with pytest.raises(T.ContractError, match=match):
        T.validate_extract(mutate(make_extract(10)))


def test_churn_exclusion_and_reject_are_null_targets():
    d = make_extract(10)
    d["exclude_churn_reason"] = None
    d["is_reject"] = 0
    d.loc[0, "exclude_churn_reason"] = "deceased"
    d.loc[1, "is_reject"] = 1
    out = T.validate_extract(d)
    assert np.isnan(out.loc[0, "y_churn"]) and out.loc[0, "y_default"] in (0, 1)
    assert np.isnan(out.loc[1, "y_churn"]) and np.isnan(out.loc[1, "y_default"])


def test_split_has_no_overlap_and_holds_out_districts():
    d = make_extract()
    d.loc[d["season"] == "2023/24-A", "farmer_id"] = [f"F2021-{i}" if i < 50 else f"T{i}" for i in range(300)]
    parts, report = T.split_extract(T.validate_extract(d), holdout_districts=HOLDOUT, **SEASONS)
    ids = {n: set(p["farmer_id"]) for n, p in parts.items()}
    assert not ids["train"] & (ids["cal"] | ids["test"] | ids["holdout"])
    assert not ids["cal"] & (ids["test"] | ids["holdout"])
    assert report["dropped_farmer_overlap_rows"]["test"] > 0
    assert set(parts["holdout"]["district"]) == set(HOLDOUT)
    assert not any(parts[n]["district"].isin(HOLDOUT).any() for n in ("train", "cal", "test"))


def test_split_fails_loudly():
    d = T.validate_extract(make_extract(50))
    with pytest.raises(ValueError, match="empty"):
        T.split_extract(d, ["2019/20-A"], ["2022/23-A"], ["2023/24-A"])
    with pytest.raises(ValueError, match="single-class"):
        T.split_extract(d.assign(y_default=0.0), **SEASONS)


def test_leakage_gate(tmp_path):
    d = make_extract()
    d["CoPayment_Days"] = d["default_gt90"] * 50
    with pytest.raises(T.LeakageError, match="CoPayment_Days"):
        T.train_bundle(d, tmp_path / "a", **SEASONS)
    assert not (tmp_path / "a").exists()
    m = T.train_bundle(d, tmp_path / "b", allow_leakage=True, **SEASONS)
    assert m["gates"]["leakage_pass"] is False and m["cost_threshold"] is None
    assert m["fairness"]["status"] == "POLICY_UNCONFIGURED"


def test_bundle_contents(bundle):
    out, m = bundle
    names = {p.name for p in out.iterdir()}
    assert names == {"manifest.json", "default.ubj", "churn.ubj", "default_params.json", "churn_params.json"}
    assert set(m["artifacts"]) == names - {"manifest.json"}
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["model_status"] == "CALIBRATED_SHADOW"
    assert m["cost_threshold"] == pytest.approx(0.5)
    assert "gender" not in m["feature_names"] and "district" not in m["feature_names"]
    for target in ("default", "churn"):
        served = m["metrics"][target]["xgboost"]
        lo, hi = served["pr_auc_ci95"]
        assert 0 <= lo <= hi <= 1 and 0 <= served["ece"] <= 1
        assert m["holdout_district_metrics"][target]["n"] > 0
    assert set(m["fairness"]["groups"]) == {"gender", "district", "slope_band"}


@pytest.mark.parametrize("approved_b,status", [(9, "PASS"), (5, "FAIL")])
def test_fairness_ratio(approved_b, status):
    d = pd.DataFrame({"gender": ["F"] * 10 + ["M"] * 10, "district": "Huye"})
    p_default = [0.1] * 10 + [0.1] * approved_b + [0.9] * (10 - approved_b)
    out = T.fairness_audit(d, p_default, [0.1] * 20, 0.5, 0.8, 0.5)
    assert out["status"] == status
    assert out["groups"]["gender"]["ratio"] == pytest.approx(approved_b / 10)
    assert out["groups"]["slope_band"]["status"] == "UNAVAILABLE"


@pytest.mark.parametrize("serve_model", ["xgboost", "logistic"])
def test_served_probability_matches_training(tmp_path, serve_model):
    """Train/serve parity for both model types and isotonic calibration."""
    data = make_extract()
    T.train_bundle(data, tmp_path / "v", calibration="isotonic", serve_model=serve_model, **SEASONS)
    engine = ScoringEngine(policy=PolicyConfig(**POLICY), slopes=SLOPES, bundle_dir=tmp_path / "v",
                           allow_failed_gates_shadow=True)  # tiny isotonic fit can miss the ECE gate
    r = engine.score(PROFILE)
    parts, _ = T.split_extract(T.validate_extract(data), **SEASONS)
    features = engine.bundle.feature_names
    categories = engine.bundle.models["default"][0]["categories"]
    predict = T.train_target(parts, "y_default", features, categories, "isotonic", serve_model)[2]
    row = pd.DataFrame([{**PROFILE, "slope_deg": SLOPES["Gasabo"]}])
    assert r.p_default == pytest.approx(predict(row)[0], abs=1e-6)


def test_engine_policy_states(bundle, monkeypatch):
    out, m = bundle
    monkeypatch.setenv("ACDC_MODEL_BUNDLE_DIR", str(out))
    r = ScoringEngine(policy=PolicyConfig(**POLICY), slopes=SLOPES).score(PROFILE)
    assert (r.model_status, r.decision, r.model_version) == ("CALIBRATED_SHADOW", "RECOMMEND", m["model_version"])
    assert len(r.reasons) >= 2 and r.p_default is not None and r.p_churn is not None
    assert r == ScoringEngine(policy=PolicyConfig(**POLICY), slopes=SLOPES).score(PROFILE)
    u = ScoringEngine(policy=PolicyConfig(), slopes=SLOPES).score(PROFILE)
    assert u.decision == "MANUAL_REVIEW" and "POLICY_UNCONFIGURED" in u.reasons and u.tier is None


@pytest.mark.parametrize("name", ["default.ubj", "churn_params.json"])
def test_tampered_or_missing_artifact_fails_closed(tmp_path, name):
    out = tmp_path / "v"
    T.train_bundle(make_extract(), out, **SEASONS)
    (out / name).write_bytes((out / name).read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ScoringEngine(policy=PolicyConfig(), slopes={}, bundle_dir=out)
    (out / name).unlink()
    with pytest.raises(RuntimeError, match="missing"):
        ScoringEngine(policy=PolicyConfig(), slopes={}, bundle_dir=out)


def test_predict_endpoint(bundle, monkeypatch):
    out, m = bundle
    monkeypatch.setenv("ACDC_MODEL_BUNDLE_DIR", str(out))
    from api import main
    monkeypatch.setattr(main.app.state, "engine", ScoringEngine(policy=PolicyConfig(**POLICY), slopes=SLOPES))
    res = TestClient(main.app).post("/predict", json={**PROFILE, "as_of_date": "2024-09-01"})
    body = res.json()
    assert res.status_code == 200
    assert body["model_status"] == "CALIBRATED_SHADOW" and body["model_version"] == m["model_version"]
    assert body["as_of_date"] == "2024-09-01"


def test_cli(tmp_path):
    make_extract().to_csv(tmp_path / "x.csv", index=False, encoding="utf-8")
    args = ["--data", str(tmp_path / "x.csv"), "--out-dir", str(tmp_path / "o"), "--train-seasons", "2021/22-A",
            "--cal-seasons", "2022/23-A", "--test-seasons", "2023/24-A"]
    assert T.main(args) == 0
    assert T.main(args) == 1  # never overwrites an existing bundle
