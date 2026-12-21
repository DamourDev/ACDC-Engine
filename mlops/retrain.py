"""LEGACY JOBLIB ONLY. Season-based retraining: stage -> gate -> human approval -> promote / rollback.

This script handles only the legacy xgb_model.joblib / metrics.joblib artefacts. It does NOT train, promote or
roll back Phase 3 calibrated bundles (.ubj/JSON): train those with src/train.py, and roll back by restoring the
previous bundle directory and manifest SHA-256 (see docs/modeling.md).

    python mlops/retrain.py --force-retrain            # train into models/versions/<version>/ only
    python mlops/retrain.py --new-data season.csv      # train if drift vs. the base data
    python mlops/retrain.py --approve <version>        # human-approved promotion into api/
    python mlops/retrain.py --rollback                 # restore the previous active version

Run once after each agricultural season closes (NISR: A Sep-Feb, B Mar-Jun, C Jul-Aug), e.g. cron:
    0 2 15 3,7,9 * cd /path/to/ACDC-Engine && python mlops/retrain.py --new-data <season.csv>
Training never writes to the live api/ directory. Rollback is a file copy (well under 10 minutes);
restart the API afterwards and update ACDC_MODEL_SHA256 / ACDC_METRICS_SHA256 if they are set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from mlops.drift import check_feature_leakage_auc, detect_drift
from src import config as C

API_DIR = PROJECT_DIR / "api"
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACTS = ("xgb_model.joblib", "metrics.joblib")
NUM_COLS = ["Age", "Income", "LoanAmount", "CreditScore", "YearsExperience",
            "SeasonA_Transactions", "SeasonB_Transactions", "SeasonC_Transactions", "slope_mean_deg"]
CAT_COLS = ["Gender", "Education", "EmploymentType", "District"]
# gate limits (status: configured, pending partner calibration)
MAX_AUC_DROP, MAX_ECE, MAX_FAIRNESS_GAP = 0.005, 0.05, 0.10

log = logging.getLogger("acdc-retrain")


# ---------------------------------------------------------------- features
def season_of_week(week: int) -> str:
    """Canonical season of a Week<n> column. ASSUMPTION: Week1 starts 1 January."""
    month = (date(2023, 1, 1) + timedelta(days=7 * (week - 1))).month
    return next(s for s, months in C.SEASON_MONTHS.items() if month in months)


def add_transactions(loans: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """Join on a real farmer key only; row position is never used as an identifier."""
    key = next((k for k in ("farmer_id", "Farmer No.") if k in loans.columns), None)
    if key is None:
        log.warning("PLACEHOLDER: loans have no farmer_id column; transaction features are omitted")
        return loans
    weeks = [c for c in tx.columns if c.startswith("Week")]
    values = tx[weeks].apply(lambda s: pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.strip().replace("-", "0"), errors="coerce"))
    agg = pd.DataFrame({key: tx["Farmer No."]})
    for season in C.SEASON_MONTHS:
        cols = [c for c in weeks if season_of_week(int(c[4:])) == season]
        agg[f"Season{season}_Transactions"] = values[cols].sum(axis=1, min_count=1)
    return loans.merge(agg.drop_duplicates(key), on=key, how="left", validate="many_to_one")


def add_slope(df: pd.DataFrame) -> pd.DataFrame:
    """District mean slope from the published DEM table, tagged area_proxy_dem."""
    if "District" not in df.columns:
        log.warning("PLACEHOLDER: data has no District column; slope is omitted (never randomised)")
        return df
    from src.ingest import load_processed
    lookup = load_processed("admin2", cache=True).merge(
        load_processed("dem_district_slope", cache=True), left_on="pcode", right_on="admin_pcode")
    out = df.copy()
    out["slope_mean_deg"] = out["District"].map(dict(zip(lookup["district"], lookup["slope_mean_deg"])))
    out["slope_source"] = np.where(out["slope_mean_deg"].notna(), C.DEM_SOURCE_AREA_PROXY, C.DEM_SOURCE_MISSING)
    return out


def split_data(df: pd.DataFrame, rng: np.random.Generator, test_frac: float = 0.2,
               time_col: str = "season", group_col: str = "farmer_id"):
    """(train, test, method). Latest season(s) as test when available; a farmer is never in both."""
    if time_col in df.columns and df[time_col].nunique() > 1:
        seasons = sorted(df[time_col].dropna().unique())  # labels must sort chronologically
        n_test = max(1, int(round(len(seasons) * test_frac)))
        test = df[df[time_col].isin(seasons[-n_test:])]
        train = df[df[time_col].isin(seasons[:-n_test])]
        if group_col in df.columns:
            train = train[~train[group_col].isin(test[group_col])]
        return train, test, "time"
    if group_col in df.columns:
        groups = rng.permutation(df[group_col].dropna().unique())
        held = df[group_col].isin(groups[: max(1, int(len(groups) * test_frac))])
        log.warning("PLACEHOLDER: no '%s' column; group split only, not time-aware", time_col)
        return df[~held], df[held], "group"
    log.warning("PLACEHOLDER: no lender '%s'/'%s' columns; random split, results are not point-in-time evidence",
                time_col, group_col)
    order = rng.permutation(len(df))
    n_test = max(1, int(len(df) * test_frac))
    return df.iloc[order[n_test:]], df.iloc[order[:n_test]], "random_placeholder"


def encode(df: pd.DataFrame, num_cols, cat_cols, columns=None) -> pd.DataFrame:
    X = pd.get_dummies(df.reindex(columns=num_cols + cat_cols), columns=cat_cols, dtype=float)
    X = X.apply(pd.to_numeric, errors="coerce")
    return X if columns is None else X.reindex(columns=columns, fill_value=0.0)


# ---------------------------------------------------------------- gate
def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def default_fairness_hook(test: pd.DataFrame, probs: np.ndarray) -> dict:
    """Gap in mean score across Gender groups. Replace with the partner lender's fairness policy."""
    if "Gender" not in test.columns:
        return {"gap": None, "passed": False}
    means = pd.Series(probs, index=test.index).groupby(test["Gender"]).mean()
    gap = float(means.max() - means.min())
    return {"gap": round(gap, 4), "passed": gap <= MAX_FAIRNESS_GAP}


def baseline_auc(live_dir: Path, test: pd.DataFrame, y) -> float:
    """Active model on the same hold-out (0.5 if there is none)."""
    path = Path(live_dir) / "xgb_model.joblib"
    if not path.exists():
        return 0.5
    model = joblib.load(path)
    cats = [c for c in CAT_COLS if c in test.columns]
    X = encode(test, NUM_COLS, cats, columns=list(model.feature_names_in_))
    return float(roc_auc_score(y, model.predict_proba(X)[:, 1]))


def promotion_gate(cand_auc, base_auc, ece, fairness: dict, leaked: list) -> dict:
    checks = {"beats_baseline": bool(cand_auc >= base_auc - MAX_AUC_DROP), "ece_ok": bool(ece <= MAX_ECE),
              "fairness_ok": bool(fairness["passed"]), "no_leakage": not leaked}
    return {"passed": all(checks.values()), "checks": checks, "auc": round(cand_auc, 4),
            "baseline_auc": round(base_auc, 4), "ece": round(ece, 4), "fairness": fairness, "leaked": leaked}


# ---------------------------------------------------------------- staging / promotion
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(version_dir: Path, **info) -> dict:
    manifest = {**info, "files": {n: sha256(version_dir / n) for n in ARTIFACTS}}
    (version_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_version(version_dir: Path) -> dict:
    manifest = json.loads((Path(version_dir) / "manifest.json").read_text(encoding="utf-8"))
    for name in ARTIFACTS:
        if sha256(Path(version_dir) / name) != manifest["files"].get(name):
            raise RuntimeError(f"checksum mismatch: {version_dir}/{name}")
    return manifest


def stage(model, metrics: dict, version: str, models_dir: Path = MODELS_DIR, **info) -> Path:
    vdir = Path(models_dir) / "versions" / version
    vdir.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, vdir / "xgb_model.joblib")
    joblib.dump(metrics, vdir / "metrics.joblib")
    write_manifest(vdir, version=version, **info)
    return vdir


def _install(src: Path, live_dir: Path) -> None:
    for name in ARTIFACTS:  # copy everything first, then atomic renames
        shutil.copy2(src / name, live_dir / f"{name}.tmp")
    for name in ARTIFACTS:
        os.replace(live_dir / f"{name}.tmp", live_dir / name)


def approve(version: str, models_dir: Path = MODELS_DIR, live_dir: Path = API_DIR) -> Path:
    """Promote a staged version (the --approve flag is the human sign-off). Returns the backup dir."""
    models_dir, live_dir = Path(models_dir), Path(live_dir)
    vdir = models_dir / "versions" / version
    if not verify_version(vdir).get("gate", {}).get("passed"):
        raise RuntimeError(f"version {version} did not pass the promotion gate")
    backup = models_dir / "versions" / f"backup-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    backup.mkdir(parents=True)
    for name in ARTIFACTS:
        shutil.copy2(live_dir / name, backup / name)
    write_manifest(backup, version=backup.name)
    _install(vdir, live_dir)
    (models_dir / "active.json").write_text(
        json.dumps({"active": version, "previous": backup.name}), encoding="utf-8")
    return backup


def rollback(models_dir: Path = MODELS_DIR, live_dir: Path = API_DIR) -> str:
    models_dir, live_dir = Path(models_dir), Path(live_dir)
    pointer = models_dir / "active.json"
    if not pointer.exists():
        raise RuntimeError("nothing to roll back: no promotion recorded")
    previous = json.loads(pointer.read_text(encoding="utf-8")).get("previous")
    if not previous:
        raise RuntimeError("no previous version recorded")
    vdir = models_dir / "versions" / previous
    verify_version(vdir)
    _install(vdir, live_dir)
    pointer.write_text(json.dumps({"active": previous, "previous": None}), encoding="utf-8")
    return previous


# ---------------------------------------------------------------- training
def train_and_stage(df: pd.DataFrame, target: str, rng: np.random.Generator, models_dir: Path = MODELS_DIR,
                    live_dir: Path = API_DIR, version: str | None = None,
                    fairness_hook=default_fairness_hook) -> tuple[Path, dict]:
    df = df.dropna(subset=[target])
    train, test, method = split_data(df, rng)
    nums = [c for c in NUM_COLS if c in train.columns and train[c].notna().any()]
    cats = [c for c in CAT_COLS if c in train.columns]
    X_train = encode(train, nums, cats)
    X_test = encode(test, nums, cats, columns=list(X_train.columns))
    y_train, y_test = train[target].astype(int), test[target].astype(int)

    model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, eval_metric="logloss",
                          random_state=42)
    model.fit(X_train, y_train)  # test is used once for the gate; nothing is tuned on it
    probs = model.predict_proba(X_test)[:, 1]
    gate = promotion_gate(
        float(roc_auc_score(y_test, probs)), baseline_auc(live_dir, test, y_test),
        expected_calibration_error(y_test, probs), fairness_hook(test, probs),
        check_feature_leakage_auc(train, nums + cats, target))

    metrics = {
        "district_slope_map": train.groupby("District")["slope_mean_deg"].first().dropna().to_dict()
        if {"District", "slope_mean_deg"} <= set(train.columns) else {},
        "median_values": {c: float(train[c].median()) for c in nums},
        "mode_values": {c: str(train[c].mode()[0]) for c in cats},
    }
    version = version or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    vdir = stage(model, metrics, version, models_dir, gate=gate, split=method, target=target,
                 model_status="LEGACY_PROTOTYPE" if target == "LoanApproved" else "UNREVIEWED",
                 slope_source=C.DEM_SOURCE_AREA_PROXY if "slope_mean_deg" in nums else C.DEM_SOURCE_MISSING)
    return vdir, gate


def main(argv=None):
    ap = argparse.ArgumentParser(description="ACDC-Engine season-based retraining")
    ap.add_argument("--data", type=Path, default=PROJECT_DIR / "loan_risk_prediction_dataset.csv")
    ap.add_argument("--new-data", type=Path, help="new season extract with the same schema")
    ap.add_argument("--transactions", type=Path, default=PROJECT_DIR / "farmers_salary_transactions.csv")
    ap.add_argument("--target", default="LoanApproved")
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--drift-threshold", type=float, default=0.20)
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--live-dir", type=Path, default=API_DIR)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--approve", metavar="VERSION", help="human approval: promote a staged version")
    action.add_argument("--rollback", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")

    if args.rollback:
        log.info("rolled back to %s", rollback(args.models_dir, args.live_dir))
        return
    if args.approve:
        backup = approve(args.approve, args.models_dir, args.live_dir)
        log.info("promoted %s (backup: %s)", args.approve, backup.name)
        return

    df = pd.read_csv(args.data, encoding="utf-8")
    drifted = False
    if args.new_data:
        new = pd.read_csv(args.new_data, encoding="utf-8")
        drifted = detect_drift(df, new, NUM_COLS, args.drift_threshold)["drift_detected"]
        df = pd.concat([df, new], ignore_index=True)
    if not (drifted or args.force_retrain):
        log.info("no drift / no new season data: nothing to do (use --force-retrain to override)")
        return
    if args.transactions.exists():
        df = add_transactions(df, pd.read_csv(args.transactions, encoding="utf-8"))
    df = add_slope(df)
    vdir, gate = train_and_stage(df, args.target, np.random.default_rng(42), args.models_dir, args.live_dir)
    log.info("staged %s | gate: %s", vdir, json.dumps(gate))
    log.info("live artefacts unchanged; after review run: --approve %s", vdir.name)


if __name__ == "__main__":
    main()
