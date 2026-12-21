"""SYNTHETIC_DEMO end-to-end run: invented lender rows -> src/train.py -> bundle -> ScoringEngine -> POST /predict.

    python scripts/run_synthetic_demo.py [--keep-out DIR]

NOT FOR LENDING DECISIONS. Every row and label is invented. Output goes to a temporary directory (deleted on
exit) unless --keep-out is given. Nothing is written to api/ or models/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import config as C
from src import scoring as S
from src import train as T

BANNER = "SYNTHETIC_DEMO — NOT FOR LENDING DECISIONS"
ROWS_PER_SEASON = 600
# lender season -> decision date; the context join takes the latest data-v2 season of the same letter
SEASON_DATES = {"2024/25-A": "2024-10-15", "2024/25-B": "2025-03-01",
                "2024/25-C": "2025-07-01", "2025/26-A": "2025-09-01"}
SPLIT = {"train_seasons": ["2024/25-A", "2024/25-B"], "cal_seasons": ["2024/25-C"], "test_seasons": ["2025/26-A"]}
HOLDOUT = ["Bugesera", "Gakenke"]
FEATURES = ["CreditScore", "CoPayment_Days", "Income", "LoanAmount", "season_rain_mm", "peak_ndvi",
            "mean_ndvi", "slope_deg"]
DEMO_POLICY = {"margin": 0.2, "loss": 0.8, "med_cutoff": 0.4, "churn_cutoff": 0.5}  # arbitrary, not calibrated
BUNDLE_FILES = {"manifest.json", "default.ubj", "churn.ubj", "default_params.json", "churn_params.json"}


def make_synthetic_extract() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    frames = []
    for season, as_of in SEASON_DATES.items():
        n = ROWS_PER_SEASON
        score = rng.uniform(300, 850, n).round()
        delay = rng.integers(0, 91, n).astype(float)
        risk = -1.6 - (score - 575) / 130 + (delay - 45) / 35
        reject = (rng.random(n) < 0.05).astype(int)
        reason = np.where(rng.random(n) < 0.03, rng.choice(C.CHURN_EXCLUDED_REASONS, n), None)
        default = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(float)
        churn = (rng.random(n) < 1 / (1 + np.exp(-(-1.0 + (delay - 45) / 40)))).astype(float)
        frames.append(pd.DataFrame({
            "farmer_id": [f"SYN-{season}-{i:04d}" for i in range(n)], "season": season,
            "district": np.resize(np.array(C.DISTRICTS), n), "as_of_date": as_of, "available_at": as_of,
            "default_gt90": np.where(reject == 1, np.nan, default),
            "churn_next_season": np.where((reject == 1) | pd.notna(reason), np.nan, churn),
            "exclude_churn_reason": reason, "gender": rng.choice(C.GENDERS, n), "is_reject": reject,
            "CreditScore": score, "CoPayment_Days": delay,
            "Income": rng.uniform(80_000, 600_000, n).round(), "LoanAmount": rng.uniform(50_000, 500_000, n).round()}))
    return pd.concat(frames, ignore_index=True)


def snapshot() -> dict:
    """(size, mtime) of every file in api/ and models/, bytecode caches aside."""
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns)
            for d in ("api", "models") for p in (ROOT / d).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


@contextmanager
def env(**values):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def verify_bundle(bundle: Path) -> str:
    """Exactly the pickle-free files, each matching its manifest hash. Returns the manifest SHA-256."""
    names = {p.name for p in bundle.iterdir()}
    if names != BUNDLE_FILES:
        raise RuntimeError(f"unexpected bundle files: {sorted(names)}")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifacts"].items():
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"checksum mismatch for {name}")
    return hashlib.sha256((bundle / "manifest.json").read_bytes()).hexdigest()


def predict_via_api(engine, body: dict) -> dict:
    # set before importing api.main, so that a developer's .env cannot change the demo (dotenv never overrides)
    with env(ACDC_REQUIRE_AUTH="false", ACDC_MODEL_BUNDLE_DIR="", ACDC_REQUIRE_MANIFEST_SHA256="false",
             ACDC_BUNDLE_MANIFEST_SHA256=""):
        from fastapi.testclient import TestClient

        from api import main as api

        previous, api.app.state.engine = api.app.state.engine, engine
        try:
            response = TestClient(api.app).post("/predict", json=body)
        finally:
            api.app.state.engine = previous
    response.raise_for_status()
    return response.json()


def run(out: Path) -> None:
    bundle = out / "bundle"
    context = S.load_context_tables()
    if not context:
        raise RuntimeError("data-v2 context tables unavailable (network needed on first use)")
    data = make_synthetic_extract()
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "SYNTHETIC_DEMO_extract.csv", index=False, encoding="utf-8")
    manifest = T.train_bundle(data, bundle, holdout_districts=HOLDOUT, feature_cols=FEATURES, context=context,
                              **SPLIT, **DEMO_POLICY)
    sha = verify_bundle(bundle)

    body = {"Gender": "Female", "Education": "High School", "EmploymentType": "Self-Employed", "District": "Gasabo",
            "CreditScore": 690, "CoPayment_Days": 5, "Income": 300000, "LoanAmount": 150000,
            "SeasonA_Transactions": 40, "season": "A", "as_of_date": "2025-09-01"}
    with env(ACDC_BUNDLE_MANIFEST_SHA256=sha, ACDC_REQUIRE_MANIFEST_SHA256="true"):
        engine = S.ScoringEngine(policy=S.PolicyConfig(**DEMO_POLICY), context=context, bundle_dir=bundle,
                                 allow_failed_gates_shadow=True)
    direct = engine.score(body).model_dump(mode="json")
    served = predict_via_api(engine, body)
    if served != direct or served["p_default"] is None or served["p_churn"] is None:
        raise RuntimeError(f"ScoringEngine and /predict disagree or lack probabilities: {direct} != {served}")

    print(BANNER)
    print(f"rows={len(data)} model_version={manifest['model_version']} manifest_sha256={sha}")
    for target, m in manifest["metrics"].items():
        served_m = m[manifest["served_model"]]
        print(f"{target}: roc_auc={served_m['roc_auc']:.3f} ece={served_m['ece']:.3f} (synthetic labels)")
    print(f"gates: leakage_pass={manifest['gates']['leakage_pass']} ece_pass={manifest['gates']['ece_pass']} "
          f"fairness={manifest['gates']['fairness_status']}")
    print(f"/predict: decision={served['decision']} tier={served['tier']} p_default={served['p_default']:.3f} "
          f"p_churn={served['p_churn']:.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep-out", type=Path, help="keep the synthetic extract and bundle in this directory")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if a.keep_out and any(a.keep_out.resolve().is_relative_to(ROOT / d) for d in ("api", "models")):
        print("--keep-out must not be inside api/ or models/")
        return 1
    before = snapshot()
    try:
        if a.keep_out:
            run(a.keep_out.resolve())
        else:
            with tempfile.TemporaryDirectory() as tmp:
                run(Path(tmp))
    except (ValueError, RuntimeError, OSError) as e:
        print(f"{BANNER}\nFAILED: {e}")
        return 1
    if snapshot() != before:
        print("FAILED: files in api/ or models/ changed")
        return 1
    print("writes to api/ or models/: none")
    print(BANNER)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # the banner has a non-ASCII dash
    sys.exit(main())
