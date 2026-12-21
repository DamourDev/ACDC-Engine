from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from api import main
from src import config as C
from src.scoring import PolicyConfig, ScoringEngine

client = TestClient(main.app)

VALID = {
    "Gender": "Male", "Education": "High School", "EmploymentType": "Self-Employed", "District": "Gasabo",
    "CreditScore": 650, "CoPayment_Days": 12, "Age": 34, "Income": 150000, "LoanAmount": 500000,
    "YearsExperience": 5, "SeasonA_Transactions": 120, "SeasonB_Transactions": 140, "SeasonC_Transactions": 90,
}
SLOPES = {"Gasabo": 25.0}
# test-only values, not calibrated business parameters
TEST_POLICY = PolicyConfig(margin=0.1, loss=0.4, med_cutoff=0.5, churn_cutoff=0.5)


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    """Offline, unconfigured engine by default."""
    e = ScoringEngine(policy=PolicyConfig(), slopes=SLOPES)
    monkeypatch.setattr(main.app.state, "engine", e)
    return e


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["data_release_tag"] == C.DATA_RELEASE_TAG
    assert body["model_status"] == "LEGACY_PROTOTYPE" and body["policy_status"] == "POLICY_UNCONFIGURED"


def test_unconfigured_policy_is_manual_review():
    body = client.post("/predict", json=VALID).json()
    assert body["decision"] == "MANUAL_REVIEW" and body["policy_status"] == "POLICY_UNCONFIGURED"
    assert {"POLICY_UNCONFIGURED", "CHURN_MODEL_PENDING"} <= set(body["reasons"])
    assert body["p_default"] is None and body["p_churn"] is None and body["tier"] is None


def test_configured_policy_with_legacy_model_still_manual_review(monkeypatch):
    monkeypatch.setattr(main.app.state, "engine", ScoringEngine(policy=TEST_POLICY, slopes=SLOPES))
    body = client.post("/predict", json=VALID).json()
    assert body["decision"] == "MANUAL_REVIEW" and body["policy_status"] == "POLICY_CONFIGURED"
    assert "CHURN_MODEL_PENDING" in body["reasons"]


def test_injected_calibrated_scorer_recommends(monkeypatch):
    monkeypatch.setattr(main.app.state, "engine", ScoringEngine(
        policy=TEST_POLICY, slopes=SLOPES, scorer=lambda p: (0.05, 0.1), scorer_version="test-v1"))
    r = client.post("/predict", json=VALID)
    body = r.json()
    assert r.status_code == 200
    assert body["decision"] == "RECOMMEND" and body["tier"] == 1 and len(body["reasons"]) >= 2
    assert body["model_version"] == "test-v1" and body["model_status"] == "CALIBRATED_SHADOW"
    assert body["as_of_date"] == date.today().isoformat()


@pytest.mark.parametrize("drop", [["District"], ["SeasonA_Transactions", "SeasonB_Transactions",
                                                 "SeasonC_Transactions"]])
def test_thin_file(drop):
    r = client.post("/predict", json={k: v for k, v in VALID.items() if k not in drop})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "MANUAL_REVIEW" and body["reasons"] == ["INSUFFICIENT_TELEMETRY"]
    assert body["tier"] is None and body["p_default"] is None and body["p_churn"] is None


@pytest.mark.parametrize("field,value", [
    ("District", "Atlantis"), ("Education", "Primary"), ("EmploymentType", "Self-employed"),
    ("EmploymentType", "Employed"), ("Age", 10), ("Income", -1),
    ("as_of_date", (date.today() + timedelta(days=1)).isoformat()), ("district", "Gasabo"),
])
def test_invalid_input(field, value):
    r = client.post("/predict", json={**VALID, field: value})
    assert r.status_code == 422
    assert any(field in d["loc"] for d in r.json()["detail"])


def test_batch_preserves_order_and_reports_row_errors():
    r = client.post("/predict_batch", json=[VALID, {**VALID, "Age": 10}, {}, 5])
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["row_index"] for x in res] == [0, 1, 2, 3]
    assert res[0]["decision"] == "MANUAL_REVIEW"
    assert res[1]["error"]["code"] == "VALIDATION_ERROR"
    assert res[2]["reasons"] == ["INSUFFICIENT_TELEMETRY"]
    assert res[3]["error"]["code"] == "VALIDATION_ERROR"


def test_oversized_batch(monkeypatch):
    monkeypatch.setattr(main, "MAX_BATCH_SIZE", 2)
    assert client.post("/predict_batch", json=[VALID] * 3).status_code == 422
