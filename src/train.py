"""Train calibrated Default and Churn models from a partner-lender extract (no SMOTE, no synthetic labels).

    python -m src.train --data extract.csv --out-dir <dir> \
        --train-seasons 2021/22-A --cal-seasons 2022/23-A --test-seasons 2023/24-A \
        [--holdout-districts Bugesera Gakenke] [--margin M --loss L --med-cutoff X --churn-cutoff Y]

The bundle is pickle-free (XGBoost UBJ + JSON + SHA-256 manifest) and served via ACDC_MODEL_BUNDLE_DIR.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from mlops.drift import check_feature_leakage_auc

from . import config as C
from . import features as F
from . import labels as L
from . import policy as P
from . import scoring as S

log = logging.getLogger("acdc-train")

SEED = 42
ECE_MAX, FAIRNESS_MIN_RATIO, LEAKAGE_AUC = C.ECE_MAX, C.FAIRNESS_MIN_RATIO, C.LEAKAGE_AUC
BOOTSTRAP_N = 1000
SPLITS = ("train", "cal", "test", "holdout")
TARGET_COLS = {"default": "y_default", "churn": "y_churn"}
REQUIRED = ("farmer_id", "season", "district", "as_of_date", "available_at", "default_gt90", "churn_next_season")
# never model features: identifiers, audit attributes, labels and label sources
NON_FEATURES = set(REQUIRED) | set(TARGET_COLS.values()) | {
    "exclude_churn_reason", "gender", "Gender", "District", "is_reject", "slope_source",
    "is_partial_season", "context_season_label", "dpd_max", "written_off", "had_credit_t", "active_t_plus_1", "season_label", "excluded_reason"}
SEASON_PATTERN = r"^\d{4}/\d{2}-[ABC]$"


class ContractError(ValueError):
    """The lender extract violates the input contract."""


class LeakageError(ValueError):
    """A single feature predicts a target suspiciously well."""


# ---------------------------------------------------------------- input contract
def _binary(s: pd.Series, name: str, nullable: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    bad = (s.notna() & ~num.isin([0, 1])) | (s.isna() & ~nullable)
    if bad.any():
        raise ContractError(f"invalid label: {name} must be 0/1 ({int(bad.sum())} bad rows)")
    return num.astype("float64")


def validate_extract(df: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    """Return a validated copy with y_default / y_churn; raise ContractError otherwise."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ContractError(f"missing required columns: {missing}")
    if df.empty:
        raise ContractError("extract has no rows")
    out = df.reset_index(drop=True).copy()
    for col in ("farmer_id", "season"):
        if out[col].isna().any() or (out[col].astype(str).str.strip() == "").any():
            raise ContractError(f"{col} has empty values")
        out[col] = out[col].astype(str).str.strip()
    if not out["season"].str.match(SEASON_PATTERN).all():
        raise ContractError("season must look like '2023/24-A'")
    if out.duplicated(["farmer_id", "season"]).any():
        raise ContractError("duplicate (farmer_id, season) rows")
    unknown = sorted(set(out["district"].astype(str)) - set(C.DISTRICTS))
    if unknown:
        raise ContractError(f"unmapped districts: {unknown[:10]}")

    as_of = pd.to_datetime(out["as_of_date"], errors="coerce")
    if as_of.isna().any():
        raise ContractError("as_of_date has missing/unparseable values")
    if (as_of > pd.Timestamp(today or date.today())).any():
        raise ContractError("as_of_date cannot be in the future")
    avail = pd.to_datetime(out["available_at"], errors="coerce")
    if avail.isna().any():
        raise ContractError("leakage gate: available_at has missing/unparseable values")
    late = int((avail > as_of).sum())
    if late:
        raise ContractError(f"leakage gate: {late} rows have available_at > as_of_date")
    out["as_of_date"] = as_of

    if "is_reject" in out:
        reject = _binary(out["is_reject"], "is_reject", out["is_reject"].isna()).fillna(0).astype(bool)
    else:
        reject = pd.Series(False, index=out.index)
    out["is_reject"] = reject
    reason = out["exclude_churn_reason"] if "exclude_churn_reason" in out else pd.Series(None, index=out.index)
    reason = reason.astype(object).where(reason.notna() & (reason.astype(str).str.strip() != ""), None)
    bad = sorted(set(reason.dropna()) - set(C.CHURN_EXCLUDED_REASONS))
    if bad:
        raise ContractError(f"unknown exclude_churn_reason values: {bad}")

    dflt = _binary(out["default_gt90"], "default_gt90", reject)
    churn = _binary(out["churn_next_season"], "churn_next_season", reject | reason.notna())
    # rejected applicants have no observed outcome: never supervised targets
    out["y_default"] = L.label_default(dflt.eq(1), False).where(~reject & dflt.notna())
    out["y_churn"] = L.label_churn(~reject, churn.eq(0), reason).where(churn.notna())
    return out


def add_context_features(data: pd.DataFrame, context: dict) -> pd.DataFrame:
    """Overwrite the context columns with the serving definition (district x season letter at as_of_date).

    Any slope_deg in the extract is replaced: the API cannot supply parcel slope until parcel polygons exist."""
    keys = list(zip(data["district"], data["season"].str[-1], data["as_of_date"]))
    found = {k: F.resolve_district_season_features(k[0], context, season=k[1], as_of_date=k[2]) for k in set(keys)}
    extra = pd.DataFrame([found[k] for k in keys], index=data.index).rename(
        columns={"season_label": "context_season_label"})
    return pd.concat([data.drop(columns=[c for c in extra if c in data]), extra], axis=1)


# ---------------------------------------------------------------- splitting
def split_extract(df: pd.DataFrame, train_seasons, cal_seasons, test_seasons, holdout_districts=()):
    """Temporal + farmer-group split of a validated extract -> ({split: frame}, report).

    Farmers seen in an earlier split are dropped from later ones. Holdout districts never enter
    train/cal/test; their test-season rows form the unseen-district set."""
    seasons = {"train": list(train_seasons or []), "cal": list(cal_seasons or []), "test": list(test_seasons or [])}
    for name, values in seasons.items():
        if not values:
            raise ValueError(f"{name}_seasons is empty")
    if not (max(seasons["train"]) < min(seasons["cal"]) and max(seasons["cal"]) < min(seasons["test"])):
        raise ValueError("seasons must be strictly ordered in time: train < cal < test")
    holdout_districts = list(holdout_districts or [])
    unknown = sorted(set(holdout_districts) - set(C.DISTRICTS))
    if unknown:
        raise ValueError(f"unknown holdout districts: {unknown}")

    rows = df[~df["is_reject"]]
    held = rows["district"].isin(holdout_districts)
    parts, seen, dropped = {}, set(), {}
    for name in ("train", "cal", "test"):
        part = rows[~held & rows["season"].isin(seasons[name])]
        overlap = part["farmer_id"].isin(seen)
        dropped[name] = int(overlap.sum())
        parts[name] = part[~overlap]
        seen |= set(parts[name]["farmer_id"])
    used = set(parts["train"]["farmer_id"]) | set(parts["cal"]["farmer_id"])
    hold = rows[held & rows["season"].isin(seasons["test"])]
    parts["holdout"] = hold[~hold["farmer_id"].isin(used)]

    for name in SPLITS:
        if name == "holdout" and not holdout_districts:
            continue
        if parts[name].empty:
            raise ValueError(f"{name} split is empty (after farmer-overlap and district holdout filtering)")
    for name in ("train", "cal", "test"):
        for target, col in TARGET_COLS.items():
            if parts[name][col].dropna().nunique() < 2:
                raise ValueError(f"{name} split is single-class or empty for target '{target}'")
    report = {"seasons": seasons, "holdout_districts": holdout_districts,
              "rows": {n: int(len(parts[n])) for n in SPLITS}, "dropped_farmer_overlap_rows": dropped,
              "rejected_rows_excluded": int(df["is_reject"].sum())}
    return parts, report


# ---------------------------------------------------------------- metrics
def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx)))


def pr_auc_ci(y, p, n_boot: int = BOOTSTRAP_N):
    y, p = np.asarray(y), np.asarray(p)
    rng, scores = np.random.default_rng(SEED), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            scores.append(average_precision_score(y[i], p[i]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])] if scores else None


def evaluate(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return {"n": 0, "positives": 0, "roc_auc": None, "pr_auc": None, "pr_auc_ci95": None,
                "brier": None, "ece": None, "ece_pass": None}
    both = len(np.unique(y)) == 2
    ece = expected_calibration_error(y, p)
    return {"n": int(len(y)), "positives": int(y.sum()),
            "roc_auc": float(roc_auc_score(y, p)) if both else None,
            "pr_auc": float(average_precision_score(y, p)) if both else None,
            "pr_auc_ci95": pr_auc_ci(y, p) if both else None,
            "brier": float(brier_score_loss(y, p)), "ece": ece, "ece_pass": bool(ece <= ECE_MAX)}


def approval_ratio(groups: pd.Series, approved: np.ndarray) -> dict:
    """min_group_rate / max_group_rate over non-null groups."""
    g = pd.DataFrame({"g": groups.to_numpy(), "a": approved}).dropna(subset=["g"])
    rates = g.groupby("g")["a"].mean()
    if len(rates) < 2 or rates.max() == 0:
        return {"status": "UNAVAILABLE", "reason": "fewer than 2 groups or no approvals"}
    ratio = float(rates.min() / rates.max())
    return {"status": "PASS" if ratio >= FAIRNESS_MIN_RATIO else "FAIL", "ratio": ratio,
            "rates": {str(k): float(v) for k, v in rates.items()},
            "n": {str(k): int(v) for k, v in g["g"].value_counts().items()}}


def fairness_audit(df: pd.DataFrame, p_default, p_churn, cutoff, med_cutoff, churn_cutoff) -> dict:
    """Approved = tier 1 or 2 under src/policy.py."""
    if None in (cutoff, med_cutoff, churn_cutoff):
        return {"status": "POLICY_UNCONFIGURED", "groups": {}}
    approved = np.array([P.assign_tier(float(d), float(c), cutoff, med_cutoff, churn_cutoff) <= 2
                         for d, c in zip(p_default, p_churn)])
    columns = {"gender": next((df[c] for c in ("gender", "Gender") if c in df), None),
               "district": df["district"], "slope_band": None}
    if "slope_deg" in df:
        slope = pd.to_numeric(df["slope_deg"], errors="coerce")
        band = np.where(slope >= C.STEEP_SLOPE_DEG, "steep", "moderate")
        columns["slope_band"] = pd.Series(band, index=df.index).where(slope.notna())
    groups = {k: {"status": "UNAVAILABLE", "reason": "column absent"} if v is None
              else approval_ratio(v, approved) for k, v in columns.items()}
    states = {g["status"] for g in groups.values()}
    status = "FAIL" if "FAIL" in states else "PASS" if "PASS" in states else "UNAVAILABLE"
    return {"status": status, "min_ratio": FAIRNESS_MIN_RATIO, "groups": groups}


# ---------------------------------------------------------------- fitting
def _fit_logistic_params(X: np.ndarray, y: np.ndarray) -> dict:
    median = np.nanmedian(X, axis=0)
    filled = np.where(np.isnan(X), median, X)
    mean, scale = filled.mean(axis=0), filled.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    lr = LogisticRegression(max_iter=5000, random_state=SEED).fit((filled - mean) / scale, y)
    return {"median": median.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def _fit_calibrator(scores: np.ndarray, y: np.ndarray, method: str) -> dict:
    """Fitted on held-out calibration scores only; stored as plain numbers (no sklearn objects)."""
    if method == "sigmoid":
        lr = LogisticRegression(C=1e10, max_iter=5000).fit(scores.reshape(-1, 1), y)
        return {"method": "sigmoid", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, y)
    return {"method": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def train_target(parts: dict, col: str, features: list, categories: dict, calibration: str, serve_model: str):
    """Fit baseline + candidate on train, calibrate on cal. Returns (params, xgb, predict(frame, model))."""
    data = {n: parts[n][parts[n][col].notna()] for n in ("train", "cal")}
    X = {n: S.encode_features(d, features, categories) for n, d in data.items()}
    y = {n: d[col].to_numpy(int) for n, d in data.items()}
    empty = np.isnan(X["train"]).all(axis=0)
    if empty.any():
        raise ValueError(f"{int(empty.sum())} encoded feature column(s) are entirely missing in the train split")

    lr = _fit_logistic_params(X["train"], y["train"])
    n_pos = int(y["train"].sum())
    weight = (len(y["train"]) - n_pos) / n_pos
    xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                        scale_pos_weight=weight, random_state=SEED, n_jobs=1, eval_metric="logloss")
    xgb.fit(X["train"], y["train"])

    def raw(matrix, model):
        if model == "logistic":
            return S.logistic_scores(matrix, lr)
        return xgb.predict(matrix, output_margin=True).astype(float)

    calibrators = {m: _fit_calibrator(raw(X["cal"], m), y["cal"], calibration) for m in ("logistic", "xgboost")}
    params = {"serve_model": serve_model, "categories": categories, "logistic": lr,
              "calibrators": calibrators, "scale_pos_weight": weight}

    def predict(frame, model=serve_model):
        if not len(frame):
            return np.array([])
        return S.apply_calibrator(raw(S.encode_features(frame, features, categories), model), calibrators[model])

    return params, xgb, predict


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def train_bundle(df: pd.DataFrame, out_dir, train_seasons, cal_seasons, test_seasons, holdout_districts=(),
                 feature_cols=None, margin=None, loss=None, med_cutoff=None, churn_cutoff=None,
                 calibration="sigmoid", serve_model="xgboost", allow_leakage=False, context=None) -> dict:
    """Validate, split, gate, fit both targets and write the bundle. Returns the manifest."""
    if calibration not in ("sigmoid", "isotonic") or serve_model not in ("xgboost", "logistic"):
        raise ValueError("calibration must be sigmoid|isotonic and serve_model xgboost|logistic")
    out = Path(out_dir).resolve()
    if out.is_relative_to((C.ROOT / "api").resolve()):
        raise ValueError("bundles must not be written inside api/")
    if (out / "manifest.json").exists():
        raise ValueError(f"{out} already holds a bundle; choose a new --out-dir")

    data = validate_extract(df)
    if context is not None:
        data = add_context_features(data, context)
    parts, split_report = split_extract(data, train_seasons, cal_seasons, test_seasons, holdout_districts)
    features = list(feature_cols or [c for c in data.columns if c not in NON_FEATURES])
    forbidden = sorted(set(features) & NON_FEATURES)
    absent = sorted(set(features) - set(data.columns))
    if forbidden or absent or not features:
        raise ContractError(f"bad feature list (forbidden={forbidden}, absent={absent}, n={len(features)})")
    categories = {f: sorted(parts["train"][f].dropna().astype(str).unique().tolist())
                  for f in features if not pd.api.types.is_numeric_dtype(data[f])}
    unusable = sorted(f for f, v in categories.items() if len(v) > 50 or not v)
    if unusable:
        raise ContractError(f"text columns are not usable features (empty or >50 categories): {unusable}")
    if context is None and set(features) & set(F.CONTEXT_FEATURES):
        log.warning("context features come from the extract; serving uses data-v2 (use --with-context for parity)")
    unservable = sorted(set(features) - set(S.SERVABLE_FEATURES))
    if unservable:
        log.warning("features the API cannot supply (bundle will not load for serving): %s", unservable)

    leaks = {t: check_feature_leakage_auc(parts["train"], features, col, threshold=LEAKAGE_AUC)
             for t, col in TARGET_COLS.items()}
    leaked = any(leaks.values())
    if leaked and not allow_leakage:
        raise LeakageError(f"single-feature AUC > {LEAKAGE_AUC}: {leaks}")

    cutoff = P.cost_based_cutoff(margin, loss) if margin is not None and loss is not None else None
    if None not in (cutoff, med_cutoff, churn_cutoff) and not (cutoff <= med_cutoff <= 1 and 0 <= churn_cutoff <= 1):
        raise ValueError("require margin/(margin+loss) <= med_cutoff <= 1 and 0 <= churn_cutoff <= 1")

    fitted = {t: train_target(parts, col, features, categories, calibration, serve_model)
              for t, col in TARGET_COLS.items()}
    metrics, calib, holdout = {}, {}, {}
    for target, col in TARGET_COLS.items():
        predict = fitted[target][2]
        test = parts["test"][parts["test"][col].notna()]
        metrics[target] = {m: evaluate(test[col], predict(test, m)) for m in ("logistic", "xgboost")}
        served = metrics[target][serve_model]
        calib[target] = {"method": calibration, "brier": served["brier"], "ece": served["ece"],
                         "ece_pass": served["ece_pass"]}
        unseen = parts["holdout"][parts["holdout"][col].notna()]
        holdout[target] = evaluate(unseen[col], predict(unseen)) if split_report["holdout_districts"] else None

    audit = pd.concat([parts["test"], parts["holdout"]])
    fairness = fairness_audit(audit, fitted["default"][2](audit), fitted["churn"][2](audit),
                              cutoff, med_cutoff, churn_cutoff)

    out.mkdir(parents=True, exist_ok=True)
    files = []
    for target, (params, xgb, _) in fitted.items():
        _write_json(out / f"{target}_params.json", params)
        xgb.save_model(out / f"{target}.ubj")
        files += [f"{target}_params.json", f"{target}.ubj"]
    artifacts = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in files}
    digest = hashlib.sha256("".join(artifacts[n] for n in sorted(artifacts)).encode()).hexdigest()
    manifest = {
        "bundle_schema_version": C.BUNDLE_SCHEMA_VERSION,
        "model_version": f"cal-{max(train_seasons).replace('/', '-')}-{digest[:8]}",
        "model_status": "CALIBRATED_SHADOW",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_names": features, "unservable_features": unservable, "served_model": serve_model,
        "metrics": metrics, "calibration": calib, "fairness": fairness,
        "holdout_district_metrics": holdout, "cost_threshold": cutoff,
        "policy_inputs": {"margin": margin, "loss": loss, "med_cutoff": med_cutoff, "churn_cutoff": churn_cutoff},
        "data_release_tag": C.DATA_RELEASE_TAG, "split": split_report,
        "context_source": "data_release" if context is not None else "extract",
        "gates": {"leakage_threshold": LEAKAGE_AUC, "leakage_flagged": leaks, "leakage_pass": not leaked,
                  "leakage_overridden": leaked, "ece_pass": all(c["ece_pass"] for c in calib.values()),
                  "fairness_status": fairness["status"]},
        "libraries": {"xgboost": xgboost.__version__, "scikit-learn": sklearn.__version__},
        "artifacts": artifacts,
    }
    _write_json(out / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="lender extract (.csv or .parquet)")
    ap.add_argument("--out-dir", required=True, type=Path)
    for name in ("train", "cal", "test"):
        ap.add_argument(f"--{name}-seasons", nargs="+", required=True)
    ap.add_argument("--holdout-districts", nargs="*", default=[])
    ap.add_argument("--features", nargs="+", default=None)
    for name, env in (("margin", C.MARGIN), ("loss", C.LOSS), ("med-cutoff", C.MED_CUTOFF),
                      ("churn-cutoff", C.CHURN_CUTOFF)):
        ap.add_argument(f"--{name}", type=float, default=env)
    ap.add_argument("--calibration", choices=("sigmoid", "isotonic"), default="sigmoid")
    ap.add_argument("--serve-model", choices=("xgboost", "logistic"), default="xgboost")
    ap.add_argument("--with-context", action="store_true",
                    help="join data-v2 district/season context exactly as the API does")
    ap.add_argument("--allow-leakage", action="store_true", help="save anyway; manifest records the failed gate")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        df = pd.read_parquet(a.data) if a.data.suffix == ".parquet" else \
            pd.read_csv(a.data, encoding="utf-8", dtype={"farmer_id": str})
        context = None
        if a.with_context:
            context = S.load_context_tables()
            if not context:
                raise OSError("--with-context: context tables unavailable")
        m = train_bundle(df, a.out_dir, a.train_seasons, a.cal_seasons, a.test_seasons, a.holdout_districts,
                         a.features, a.margin, a.loss, a.med_cutoff, a.churn_cutoff, a.calibration,
                         a.serve_model, a.allow_leakage, context)
    except (ValueError, OSError) as e:
        log.error("%s", e)
        return 1
    print(json.dumps({"model_version": m["model_version"], "gates": m["gates"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
