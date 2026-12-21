"""Phase 4A: security, auth, gates, feature parity, schema and docs. Offline; writes only to tmp_path."""
import hashlib
import json
import logging
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main
from db import security, seed_reference
from src import config as C
from src import features as F
from src import train as T
from src.scoring import PolicyConfig, ScoringEngine
from tests.test_api import SLOPES, VALID
from tests.test_training_pipeline import POLICY, PROFILE, SEASONS, make_extract

ATTRIBUTION = ("produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH "
               "2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.")
TABLES = ("district", "season", "farmer", "parcel", "application", "input_purchase", "parcel_season", "loan",
          "district_climate", "score", "review", "model_version")
DOCS = [C.ROOT / "docs" / f"{n}.md" for n in ("architecture", "data", "api", "modeling", "compliance-and-pilot")]
client = TestClient(main.app)


def fixture_context() -> dict:
    pcodes = [f"P{i:02d}" for i in range(len(C.DISTRICTS))]
    gasabo = pcodes[C.DISTRICTS.index("Gasabo")]
    labels = ("2023/24-A", "2023/24-B", "2024/25-A")
    avail = [pd.Timestamp(d) for d in ("2024-03-01", "2024-07-01", "2024-10-01")]
    rain = pd.DataFrame([{"admin_level": "district", "admin_pcode": p, "season_label": s, "season_rain_mm": 500.0,
                          "rain_onset": pd.NaT, "available_at": a, "is_partial_season": s == "2024/25-A"}
                         for p in pcodes for s, a in zip(labels, avail)])
    s2 = pd.DataFrame([{"district_pcode": p, "season_label": s, "peak_ndvi": np.nan if p == gasabo else 0.6,
                        "mean_ndvi": 0.5, "available_at": a, "is_partial_season": s == "2024/25-A"}
                       for p in pcodes for s, a in zip(labels, avail)])
    admin = pd.DataFrame({"pcode": pcodes, "district": C.DISTRICTS, "province": "X", "area_sqkm": 100.0,
                          "geometry_wkb": b"\x00"})
    dem = pd.DataFrame({"admin_pcode": pcodes, "slope_mean_deg": 12.0, "available_at": pd.Timestamp("2000-01-01")})
    return {"admin2": admin, "dem_district_slope": dem, "chirps_seasonal": rain, "s2_district_seasonal": s2}


# ---------------------------------------------------------------- db/security.py
def test_hmac(monkeypatch):
    monkeypatch.setenv("ACDC_HMAC_KEY", "key-one")
    a = security.pseudonymize_id("1199012345")
    assert a == security.pseudonymize_id(" 1199012345 ") and re.fullmatch(r"[0-9a-f]{64}", a)
    assert a != security.pseudonymize_id("1199012345", key="key-two")
    with pytest.raises(ValueError):
        security.pseudonymize_id("  ")
    for blank in ("", "   "):
        monkeypatch.setenv("ACDC_HMAC_KEY", blank)
        with pytest.raises(RuntimeError):
            security.pseudonymize_id("x")
    monkeypatch.delenv("ACDC_HMAC_KEY")
    with pytest.raises(RuntimeError):
        security.pseudonymize_id("x")


def test_api_keys(monkeypatch):
    keys = security.parse_lender_api_keys("l1:abc, l2:def")
    assert keys == {"l1": "abc", "l2": "def"} and security.parse_lender_api_keys(None) == {}
    for bad in ("l1", "l1:", ":abc", "l1:a,l1:b", "l1:a,l2:a"):
        with pytest.raises(ValueError):
            security.parse_lender_api_keys(bad)
    calls, real = [], security.hmac.compare_digest
    monkeypatch.setattr(security.hmac, "compare_digest", lambda a, b: calls.append(1) or real(a, b))
    assert security.verify_api_key("abc", keys) == "l1" and len(calls) == 2  # no early exit
    assert security.verify_api_key("abd", keys) is None
    assert security.verify_api_key(None, keys) is None and security.verify_api_key("é", keys) is None


# ---------------------------------------------------------------- API auth and audit
def test_auth_and_audit(monkeypatch, model_dir, caplog):
    monkeypatch.setattr(main.app.state, "engine",
                        ScoringEngine(policy=PolicyConfig(), slopes=SLOPES, model_dir=model_dir))
    monkeypatch.setenv("ACDC_REQUIRE_AUTH", "true")
    monkeypatch.setenv("ACDC_LENDER_API_KEYS", "sacco1:s3cret-key")
    for path, body in (("/predict", VALID), ("/predict_batch", [VALID])):
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers={"X-API-Key": "nope"}).status_code == 401
        with caplog.at_level(logging.INFO, logger="acdc-audit"):
            assert client.post(path, json=body, headers={"X-API-Key": "s3cret-key"}).status_code == 200
    assert client.get("/health").status_code == 200
    events = [json.loads(r.getMessage()) for r in caplog.records if r.name == "acdc-audit"]
    assert len(events) == 2
    assert set(events[0]) >= {"timestamp", "request_id", "lender_id", "decision", "tier", "model_version",
                              "model_status", "as_of_date", "latency_ms"}
    assert events[0]["lender_id"] == "sacco1"
    assert "s3cret-key" not in caplog.text and "CreditScore" not in json.dumps(events)
    monkeypatch.setenv("ACDC_LENDER_API_KEYS", "malformed")
    assert client.post("/predict", json=VALID, headers={"X-API-Key": "malformed"}).status_code == 401


# ---------------------------------------------------------------- gates and manifest hash
@pytest.fixture(scope="module")
def passing_bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("p4a") / "v"
    T.train_bundle(make_extract(), out, **SEASONS)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["gates"].update(leakage_pass=True, ece_pass=True, fairness_status="PASS")
    for cal in manifest["calibration"].values():
        cal["ece"] = 0.01
    manifest["fairness"] = {"status": "PASS", "groups": {"gender": {"status": "PASS", "ratio": 0.95}}}
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return out


def load(bundle_dir, **kw):
    return ScoringEngine(policy=PolicyConfig(), slopes=SLOPES, bundle_dir=bundle_dir, **kw)


@pytest.mark.parametrize("name,mutate", [
    ("leakage", lambda m: m["gates"].update(leakage_pass=False)),
    ("calibration", lambda m: m["calibration"]["churn"].update(ece=0.2)),
    ("fairness", lambda m: m["fairness"]["groups"]["gender"].update(ratio=0.5)),
])
def test_failed_gate_rejected_by_default(tmp_path, monkeypatch, passing_bundle, name, mutate):
    assert load(passing_bundle).model_status == "CALIBRATED_SHADOW"
    out = shutil.copytree(passing_bundle, tmp_path / "v")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    mutate(manifest)
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        load(out)
    assert load(out, allow_failed_gates_shadow=True).model_status == "CALIBRATED_SHADOW"
    monkeypatch.setenv("ACDC_ALLOW_FAILED_GATES_SHADOW", "true")
    assert load(out).model_status == "CALIBRATED_SHADOW"


def test_required_manifest_hash(monkeypatch, passing_bundle):
    monkeypatch.delenv("ACDC_BUNDLE_MANIFEST_SHA256", raising=False)
    monkeypatch.setenv("ACDC_REQUIRE_MANIFEST_SHA256", "true")
    with pytest.raises(ValueError, match="unset"):
        load(passing_bundle)
    monkeypatch.setenv("ACDC_BUNDLE_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="mismatched"):
        load(passing_bundle)
    monkeypatch.setenv("ACDC_BUNDLE_MANIFEST_SHA256",
                       hashlib.sha256((passing_bundle / "manifest.json").read_bytes()).hexdigest())
    assert load(passing_bundle).model_status == "CALIBRATED_SHADOW"


# ---------------------------------------------------------------- context parity
def test_resolver():
    ctx = fixture_context()
    out = F.resolve_district_season_features("Gasabo", ctx, as_of_date="2024-09-15")
    assert (out["season_label"], out["is_partial_season"], out["slope_source"]) == \
        ("2023/24-A", False, "area_proxy_dem")
    assert np.isnan(out["peak_ndvi"]) and out["season_rain_mm"] == 500.0 and out["slope_deg"] == 12.0
    # nothing available yet: gaps stay NaN, never 0
    early = F.resolve_district_season_features("Gasabo", ctx, season="A", as_of_date="2023-09-01")
    assert early["season_label"] is None and np.isnan(early["season_rain_mm"]) and np.isnan(early["mean_ndvi"])
    part = F.resolve_district_season_features("Huye", ctx, season="2024/25-A")
    assert part["is_partial_season"] is True
    none = F.resolve_district_season_features(None, ctx, season="B")
    assert none["slope_source"] == "missing" and np.isnan(none["slope_deg"])


def test_train_serve_context_parity(tmp_path):
    ctx, data = fixture_context(), make_extract()
    data["season"] = data["season"].replace({"2021/22-A": "2024/25-A", "2022/23-A": "2025/26-A",
                                             "2023/24-A": "2026/27-A"})
    data["as_of_date"] = data["as_of_date"].replace({"2021-09-01": "2024-09-01", "2022-09-01": "2025-09-01",
                                                    "2023-09-01": "2025-09-02"})
    seasons = dict(train_seasons=["2024/25-A"], cal_seasons=["2025/26-A"], test_seasons=["2026/27-A"])
    # make each context column vary by district so none is constant or empty in training
    rain, s2 = ctx["chirps_seasonal"], ctx["s2_district_seasonal"]
    rain["season_rain_mm"] = 400.0 + rain["admin_pcode"].str[1:].astype(int)
    s2["peak_ndvi"] = s2["peak_ndvi"] + s2["district_pcode"].str[1:].astype(int) / 1000
    features = ["CreditScore", "CoPayment_Days", "season_rain_mm", "peak_ndvi", "mean_ndvi", "slope_deg"]
    manifest = T.train_bundle(data, tmp_path / "v", feature_cols=features, context=ctx, **seasons)
    assert manifest["context_source"] == "data_release"
    engine = ScoringEngine(policy=PolicyConfig(**POLICY), context=ctx, bundle_dir=tmp_path / "v",
                           allow_failed_gates_shadow=True)
    for district in ("Gasabo", "Huye"):  # Gasabo has a cloud gap (NaN peak_ndvi)
        row = T.add_context_features(T.validate_extract(data.assign(district=district).head(1)), ctx).iloc[0]
        served = engine._model_inputs({**PROFILE, "District": district}, row["as_of_date"].date(), None, [])
        np.testing.assert_array_equal([served[n] for n in F.CONTEXT_FEATURES],
                                      [row[n] for n in F.CONTEXT_FEATURES])
        assert row["slope_source"] == "area_proxy_dem"
    result = engine.score({**PROFILE, "season": "A", "as_of_date": "2024-09-15"})
    assert "DQ_MODEL_FEATURE_IMPUTED" in result.reasons and result.p_default is not None


def test_season_field_contract():
    assert client.post("/predict", json={**VALID, "season": "A"}).status_code == 200
    assert client.post("/predict", json={**VALID, "season": "D"}).status_code == 422
    assert client.post("/predict", json={**VALID, "parcel_id": 1}).status_code == 422


# ---------------------------------------------------------------- schema, seed, docs, compose
def test_migration_static():
    sql = (C.ROOT / "db" / "migrations" / "001_init_schema.sql").read_text(encoding="utf-8")
    code = re.sub(r"--.*", "", sql)
    blocks = dict(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\);", code, re.S))
    assert set(blocks) == set(TABLES)
    assert "CREATE EXTENSION IF NOT EXISTS postgis" in code
    for t in ("farmer", "parcel", "application", "input_purchase", "parcel_season", "loan", "score", "review"):
        assert "lender_id" in blocks[t] and "available_at" in blocks[t], t
    for t in ("district", "district_climate", "score"):
        assert "available_at" in blocks[t]
    columns = re.findall(r"^\s+([a-z_0-9]+)\s+[A-Z]", "\n".join(blocks.values()), re.M)
    assert not [c for c in columns if re.search(r"national|nid|phone|email|full_name|first_name|last_name", c)]


def test_seed_dry_run(monkeypatch, capsys):
    ctx = fixture_context()
    monkeypatch.setattr(seed_reference, "load_processed", lambda n, **kw: ctx[n])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert seed_reference.main(["--dry-run"]) == 0
    assert "district=30, season=3, district_climate=90" in capsys.readouterr().out
    assert seed_reference.main([]) == 1
    with pytest.raises(ValueError, match="missing columns"):
        seed_reference.build_rows({**ctx, "admin2": ctx["admin2"].drop(columns="province")})


def test_docs_links_and_attribution():
    for path in [C.ROOT / "README.md", *DOCS]:
        text = path.read_text(encoding="utf-8")
        assert ATTRIBUTION in text, path.name
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if not target.startswith(("http://", "https://", "#", "mailto:")):
                assert (path.parent / target.split("#")[0]).exists(), f"{path.name}: {target}"
    readme = (C.ROOT / "README.md").read_text(encoding="utf-8")
    assert all(f"docs/{d.name}" in readme for d in DOCS)


def test_docs_list_every_reason_code():
    api_doc = (C.ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    source = (C.ROOT / "src" / "scoring.py").read_text(encoding="utf-8") + \
        (C.ROOT / "src" / "policy.py").read_text(encoding="utf-8")
    codes = set(re.findall(r'"((?:DQ|CREDIT|LOAN|COPAYMENT|STEEP|MODERATE|LEGACY_PROTOTYPE_MODEL|CHURN|DEFAULT_MODEL|'
                           r'MODEL_NOT|INSUFFICIENT|POLICY_UNCONFIGURED)[A-Z_]*)"', source))
    codes -= {"CREDIT_LOW", "CREDIT_GOOD"}
    assert len(codes) >= 18 and not [c for c in codes if c not in api_doc]


def test_compose_config():
    if not shutil.which("docker") or subprocess.run(["docker", "info"], capture_output=True).returncode:
        pytest.skip("DOCKER: NOT_AVAILABLE")
    import os
    env = {**os.environ, "POSTGRES_USER": "x", "POSTGRES_PASSWORD": "x", "POSTGRES_DB": "x",
           "ACDC_LENDER_API_KEYS": "x:x"}
    done = subprocess.run(["docker", "compose", "--env-file", ".env.example", "config", "--quiet"],
                          cwd=C.ROOT, env=env, capture_output=True)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
