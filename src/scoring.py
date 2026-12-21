"""Single scoring engine shared by api/main.py and dashboard/app.py.

The shipped artefacts were trained on a US `LoanApproved` target. They are NOT a default-risk or
churn model, so in LEGACY_PROTOTYPE mode p_default / p_churn / tier stay None and every applicant
goes to MANUAL_REVIEW. RECOMMEND needs a calibrated scorer AND a configured policy.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from api.schemas import FarmerProfile, ScoreResponse

from . import config as C
from . import features as F
from . import policy as P

log = logging.getLogger("acdc-scoring")

MODEL_DIR = C.ROOT / "api"
CORE_FIELDS = ("Gender", "Education", "EmploymentType", "District", "CreditScore")
SEASON_FIELDS = ("SeasonA_Transactions", "SeasonB_Transactions", "SeasonC_Transactions")
INPUT_FIELDS = tuple(FarmerProfile.model_fields)

# Descriptive reason-code bands only (status: configured). They never decide a tier.
CREDIT_LOW, CREDIT_GOOD = 580, 670
DELAY_HIGH_DAYS = 15
LOAN_TO_INCOME_HIGH = 1.0
STEEP_SLOPE_DEG = C.STEEP_SLOPE_DEG


@dataclass(frozen=True)
class PolicyConfig:
    margin: Optional[float] = None
    loss: Optional[float] = None
    med_cutoff: Optional[float] = None
    churn_cutoff: Optional[float] = None

    @classmethod
    def from_env(cls) -> "PolicyConfig":
        def read(name):
            try:
                return C._env_float(name)
            except ValueError:
                log.warning("%s is not a number; policy treated as unconfigured", name)
                return None
        return cls(read("ACDC_MARGIN"), read("ACDC_LOSS"), read("ACDC_MED_CUTOFF"), read("ACDC_CHURN_CUTOFF"))

    def cutoff(self) -> Optional[float]:
        """Cost-based cutoff, or None if anything is missing / inconsistent."""
        if self.med_cutoff is None or self.churn_cutoff is None:
            return None
        try:
            cut = P.cost_based_cutoff(self.margin, self.loss)
        except ValueError:
            return None
        return cut if cut <= self.med_cutoff <= 1.0 and 0.0 <= self.churn_cutoff <= 1.0 else None


def _verified_sha(path: Path, env_name: str) -> Optional[str]:
    """SHA-256 of an existing artefact (fail closed on mismatch); None if the file is absent."""
    if not path.is_file():
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = (os.environ.get(env_name) or "").strip().lower()
    if expected and expected != digest:
        raise RuntimeError(f"checksum mismatch for {path.name} ({env_name}); refusing to load")
    return digest


# ---------------------------------------------------------------- calibrated bundles (pickle-free)
# Features a /predict request can supply. Gender and District are deliberately not model features.
SERVABLE_FEATURES = tuple(f for f in INPUT_FIELDS
                          if f not in ("Gender", "District", "as_of_date", "season")) + F.CONTEXT_FEATURES
TARGETS = ("default", "churn")


def encode_features(df: pd.DataFrame, feature_names: list, categories: dict) -> np.ndarray:
    """Raw feature frame -> float matrix (numeric keep NaN; categoricals one-hot). Shared by train and serve."""
    cols = []
    for name in feature_names:
        if name in categories:
            values = df[name].astype(object).to_numpy()
            cols += [np.array([v == cat for v in values], dtype=float) for cat in categories[name]]
        else:
            cols.append(pd.to_numeric(df[name], errors="raise").to_numpy(dtype=float, na_value=np.nan))
    return np.column_stack(cols)


def logistic_scores(X: np.ndarray, lr: dict) -> np.ndarray:
    """Log-odds after train-split median imputation and scaling."""
    filled = np.where(np.isnan(X), np.asarray(lr["median"]), X)
    z = (filled - np.asarray(lr["mean"])) / np.asarray(lr["scale"])
    return z @ np.asarray(lr["coef"]) + lr["intercept"]


def apply_calibrator(scores: np.ndarray, cal: dict) -> np.ndarray:
    """scores are raw log-odds."""
    if cal["method"] == "sigmoid":
        return 1.0 / (1.0 + np.exp(-(cal["a"] * scores + cal["b"])))
    if cal["method"] == "isotonic":
        return np.clip(np.interp(scores, cal["x"], cal["y"]), 0.0, 1.0)
    raise ValueError(f"unknown calibration method {cal['method']!r}")


def failed_gates(manifest: dict) -> list[str]:
    """Names of the training gates a manifest failed. A missing gate record raises KeyError."""
    gates, fairness = manifest["gates"], manifest["fairness"]
    failed = []
    if gates["leakage_pass"] is not True:
        failed.append(f"leakage (single-feature AUC > {C.LEAKAGE_AUC:.2f})")
    eces = [c["ece"] for c in manifest["calibration"].values()]
    if gates["ece_pass"] is not True or any(e is None or e > C.ECE_MAX for e in eces):
        failed.append(f"calibration (ECE > {C.ECE_MAX:.2f})")
    ratios = [g.get("ratio") for g in fairness.get("groups", {}).values()]
    if (gates["fairness_status"] == "FAIL" or fairness.get("status") == "FAIL"
            or any(r is not None and r < C.FAIRNESS_MIN_RATIO for r in ratios)):
        failed.append(f"fairness (approval ratio < {C.FAIRNESS_MIN_RATIO:.2f})")
    return failed


class ModelBundle:
    """Verified Default + Churn bundle written by src/train.py.

    Integrity problems raise RuntimeError; a required-but-unpinned/mismatched manifest hash and failed
    training gates raise ValueError."""

    def __init__(self, bundle_dir, allow_failed_gates_shadow: Optional[bool] = None):
        root = Path(bundle_dir)
        raw = self._read(root / "manifest.json")
        pinned = (os.environ.get("ACDC_BUNDLE_MANIFEST_SHA256") or "").strip().lower()
        actual = hashlib.sha256(raw).hexdigest()
        if C.env_flag("ACDC_REQUIRE_MANIFEST_SHA256") and pinned != actual:
            raise ValueError("ACDC_REQUIRE_MANIFEST_SHA256=true: ACDC_BUNDLE_MANIFEST_SHA256 is "
                             f"{'mismatched' if pinned else 'unset'}; refusing to load")
        if pinned and actual != pinned:
            raise RuntimeError("checksum mismatch for manifest.json; refusing to load")
        try:
            self.manifest = json.loads(raw.decode("utf-8"))
            if self.manifest["bundle_schema_version"] != C.BUNDLE_SCHEMA_VERSION:
                raise RuntimeError("unsupported bundle schema version; refusing to load")
            if self.manifest["model_status"] != "CALIBRATED_SHADOW":
                raise RuntimeError("bundle model_status is not CALIBRATED_SHADOW; refusing to load")
            blobs = {}
            for name, digest in self.manifest["artifacts"].items():
                if Path(name).name != name:
                    raise RuntimeError("artifact names must be plain file names; refusing to load")
                blobs[name] = self._read(root / name)
                if hashlib.sha256(blobs[name]).hexdigest() != digest:
                    raise RuntimeError(f"checksum mismatch for {name}; refusing to load")
            self.version = self.manifest["model_version"]
            self.feature_names = list(self.manifest["feature_names"])
            unservable = sorted(set(self.feature_names) - set(SERVABLE_FEATURES))
            if unservable:
                raise RuntimeError(f"bundle needs features the API cannot supply: {unservable}")
            self.models = {t: self._load_target(blobs, t) for t in TARGETS}
            self.failed_gates = failed_gates(self.manifest)
        except (KeyError, ValueError, TypeError) as e:
            raise RuntimeError(f"invalid model bundle ({type(e).__name__}: {e}); refusing to load") from e
        if allow_failed_gates_shadow is None:
            allow_failed_gates_shadow = C.env_flag("ACDC_ALLOW_FAILED_GATES_SHADOW")
        if self.failed_gates:
            if not allow_failed_gates_shadow:
                raise ValueError(f"bundle failed gates: {'; '.join(self.failed_gates)}; refusing to load "
                                 "(ACDC_ALLOW_FAILED_GATES_SHADOW=true permits shadow-only evaluation)")
            log.warning("loading bundle with FAILED gates for shadow evaluation: %s", "; ".join(self.failed_gates))

    @staticmethod
    def _read(path: Path) -> bytes:
        if not path.is_file():
            raise RuntimeError(f"bundle file missing: {path.name}; refusing to load")
        return path.read_bytes()

    @staticmethod
    def _load_target(blobs: dict, target: str):
        # a KeyError here means the manifest does not checksum a required file
        params = json.loads(blobs[f"{target}_params.json"].decode("utf-8"))
        booster = None
        if params["serve_model"] == "xgboost":
            from xgboost import Booster
            booster = Booster()
            booster.load_model(bytearray(blobs[f"{target}.ubj"]))
        return params, booster

    def __call__(self, profile: dict) -> tuple:
        frame = pd.DataFrame([{f: profile.get(f) for f in self.feature_names}])
        out = []
        for t in TARGETS:
            params, booster = self.models[t]
            X = encode_features(frame, self.feature_names, params["categories"])
            if booster is None:
                scores = logistic_scores(X, params["logistic"])
            else:
                from xgboost import DMatrix
                scores = booster.predict(DMatrix(X), output_margin=True).astype(float)
            out.append(float(apply_calibrator(scores, params["calibrators"][params["serve_model"]])[0]))
        return tuple(out)


def load_district_slopes() -> dict:
    """{district name: mean slope deg} from the published DEM table (area proxy). {} if unavailable."""
    try:
        from .ingest import load_processed
        adm = load_processed("admin2", cache=True, timeout=15)
        dem = load_processed("dem_district_slope", cache=True, timeout=15)
        m = adm.merge(dem, left_on="pcode", right_on="admin_pcode")
        return dict(zip(m["district"], m["slope_mean_deg"].astype(float)))
    except Exception as e:  # offline / release unavailable: degrade with an explicit reason code
        log.warning("district slope table unavailable (%s)", type(e).__name__)
        return {}


def load_context_tables() -> dict:
    """The published data-v2 context tables. {} if unavailable."""
    try:
        from .ingest import load_processed
        return {n: load_processed(n, cache=True, timeout=15) for n in F.CONTEXT_TABLES}
    except Exception as e:  # offline / release unavailable: features stay missing, with a reason code
        log.warning("context tables unavailable (%s)", type(e).__name__)
        return {}


class ScoringEngine:
    def __init__(self, policy: Optional[PolicyConfig] = None, model_dir: Path = MODEL_DIR,
                 slopes: Optional[dict] = None, scorer: Optional[Callable] = None,
                 scorer_version: Optional[str] = None, bundle_dir: Optional[Path] = None,
                 context: Optional[dict] = None, allow_failed_gates_shadow: Optional[bool] = None):
        """scorer(profile_dict) -> (p_default, p_churn) is a calibrated model (tests inject one).
        bundle_dir (or env ACDC_MODEL_BUNDLE_DIR) loads a verified bundle as the scorer; legacy joblib is skipped."""
        self.bundle = None
        if scorer is None:
            bundle_dir = bundle_dir or os.environ.get("ACDC_MODEL_BUNDLE_DIR") or None
            if bundle_dir:
                self.bundle = ModelBundle(bundle_dir, allow_failed_gates_shadow)
                scorer, scorer_version = self.bundle, self.bundle.version
        elif bundle_dir:
            raise ValueError("pass either scorer or bundle_dir, not both")
        model_path, metrics_path = Path(model_dir) / "xgb_model.joblib", Path(model_dir) / "metrics.joblib"
        # verify BEFORE unpickling
        model_sha = None if self.bundle else _verified_sha(model_path, "ACDC_MODEL_SHA256")
        metrics_sha = None if self.bundle else _verified_sha(metrics_path, "ACDC_METRICS_SHA256")
        loaded = model_sha is not None and metrics_sha is not None
        self.model = joblib.load(model_path) if loaded else None
        self.metrics = joblib.load(metrics_path) if loaded else None
        self.policy = policy if policy is not None else PolicyConfig.from_env()
        self.scorer = scorer
        if scorer is None and not loaded:
            log.warning("model artefacts missing in %s; every applicant goes to MANUAL_REVIEW", model_dir)
            self.model_status, self.model_version = "NO_MODEL_LOADED", "none"
        elif scorer is None:
            self.model_status, self.model_version = "LEGACY_PROTOTYPE", f"legacy-loanapproved-{model_sha[:8]}"
        else:
            if not scorer_version:
                raise ValueError("scorer_version is required with a scorer")
            self.model_status, self.model_version = "CALIBRATED_SHADOW", scorer_version
        self._slopes = slopes
        self._context = context

    @property
    def policy_status(self) -> str:
        return "POLICY_UNCONFIGURED" if self.policy.cutoff() is None else "POLICY_CONFIGURED"

    @property
    def slopes(self) -> dict:
        if self._slopes is None:
            self._slopes = load_district_slopes()
        return self._slopes

    def _model_inputs(self, p: dict, as_of: date, season: Optional[str], evidence: list) -> dict:
        """Request fields plus server-side district/season context (same helper as src/train.py)."""
        needed = set(self.bundle.feature_names) & set(F.CONTEXT_FEATURES)
        if not needed:
            return p
        context = self._context
        # an injected/loaded slope table alone is enough when slope is the only context feature
        if context is None and (needed != {"slope_deg"} or self._slopes is None):
            context = load_context_tables()
            if context:  # a failed load is retried on the next request
                self._context = context
        if context:
            found = F.resolve_district_season_features(p["District"], context, season=season, as_of_date=as_of)
            if found["is_partial_season"] and needed != {"slope_deg"}:
                evidence.append("DQ_CONTEXT_PARTIAL_SEASON")
            return {**p, **{n: found[n] for n in needed}}
        if needed != {"slope_deg"}:
            evidence.append("DQ_CONTEXT_UNAVAILABLE")
        return {**p, **({"slope_deg": self.slopes.get(p["District"])} if "slope_deg" in needed else {})}

    def is_thin_file(self, profile: dict, as_of: date) -> bool:
        """Checked on raw values, before any imputation. One history row per observed season."""
        rows = [{"season_label": f[:7], "available_at": as_of, **{c: profile.get(c) for c in CORE_FIELDS}}
                for f in SEASON_FIELDS if profile.get(f) is not None]
        hist = pd.DataFrame(rows, columns=["season_label", "available_at", *CORE_FIELDS])
        q = F.compute_data_quality_flags(hist, as_of, min_seasons=1, required_fields=CORE_FIELDS)
        return q["is_thin_file"] or bool(q["missing_fields"])

    def _evidence_codes(self, p: dict) -> list[str]:
        cs = p["CreditScore"]
        codes = ["CREDIT_SCORE_LOW" if cs < CREDIT_LOW else
                 "CREDIT_SCORE_GOOD" if cs >= CREDIT_GOOD else "CREDIT_SCORE_FAIR"]
        if p.get("Income") is None or p.get("LoanAmount") is None:
            codes.append("DQ_INCOME_OR_LOAN_AMOUNT_MISSING")
        else:
            high = p["Income"] == 0 or p["LoanAmount"] / p["Income"] > LOAN_TO_INCOME_HIGH
            codes.append("LOAN_TO_INCOME_HIGH" if high else "LOAN_TO_INCOME_OK")
        delay = p.get("CoPayment_Days")
        codes.append("DQ_COPAYMENT_DELAY_MISSING" if delay is None else
                     "COPAYMENT_DELAY_HIGH" if delay > DELAY_HIGH_DAYS else "COPAYMENT_DELAY_LOW")
        slope, _ = F.compute_parcel_slope(dem_lookup=self.slopes.get(p["District"]), return_source=True)
        codes.append("DQ_TERRAIN_UNAVAILABLE" if slope is None else
                     "STEEP_TERRAIN_AREA_PROXY_DEM" if slope >= STEEP_SLOPE_DEG else
                     "MODERATE_TERRAIN_AREA_PROXY_DEM")
        return codes

    def score(self, profile) -> ScoreResponse:
        if not isinstance(profile, FarmerProfile):
            profile = FarmerProfile.model_validate(profile)
        p = profile.model_dump()
        as_of = p.pop("as_of_date") or date.today()
        season = p.pop("season")
        base = dict(model_version=self.model_version, model_status=self.model_status,
                    as_of_date=as_of, policy_status=self.policy_status)

        if self.is_thin_file(p, as_of):
            out = P.build_decision_payload(is_thin_file=True, as_of_date=as_of)
            missing = ["MODEL_NOT_LOADED"] if self.model_status == "NO_MODEL_LOADED" else []
            return ScoreResponse(decision=out["decision"], reasons=out["reasons"] + missing, **base)

        evidence = self._evidence_codes(p)
        p_default = p_churn = None
        blockers = []
        if self.model_status == "NO_MODEL_LOADED":
            blockers.append("MODEL_NOT_LOADED")
        elif self.scorer is None:
            blockers += ["LEGACY_PROTOTYPE_MODEL", "CHURN_MODEL_PENDING"]
        else:
            inputs = p
            if self.bundle is not None:
                inputs = self._model_inputs(p, as_of, season, evidence)
                if any(pd.isna(inputs.get(n)) for n in self.bundle.feature_names):
                    evidence.append("DQ_MODEL_FEATURE_IMPUTED")
            p_default, p_churn = self.scorer(inputs)
            if p_churn is None:
                blockers.append("CHURN_MODEL_PENDING")
            if p_default is None:
                blockers.append("DEFAULT_MODEL_PENDING")
        cut = self.policy.cutoff()
        if cut is None:
            blockers.append("POLICY_UNCONFIGURED")
        if blockers:
            return ScoreResponse(decision="MANUAL_REVIEW", p_default=p_default, p_churn=p_churn,
                                 reasons=blockers + evidence, **base)

        out = P.build_decision_payload(
            p_default=p_default, p_churn=p_churn, reasons=evidence, cutoff=cut, med_cutoff=self.policy.med_cutoff,
            churn_cutoff=self.policy.churn_cutoff, model_version=self.model_version, as_of_date=as_of)
        return ScoreResponse(decision=out["decision"], tier=out["tier"], p_default=out["p_default"],
                             p_churn=out["p_churn"], reasons=out["reasons"], **base)

    def score_batch(self, rows: list) -> list[dict]:
        """Order-preserving; one result or structured error per input row, never a traceback."""
        results = []
        for i, row in enumerate(rows):
            try:
                results.append({"row_index": i, **self.score(row).model_dump(mode="json")})
            except ValidationError as e:
                results.append({"row_index": i, "error": {"code": "VALIDATION_ERROR",
                                                          "details": field_errors(e.errors())}})
            except Exception as e:
                log.error("row %d scoring failed: %s", i, type(e).__name__)
                results.append({"row_index": i, "error": {"code": "SCORING_ERROR", "details": []}})
        return results


def field_errors(errors) -> list[dict]:
    """Field-level errors without echoing submitted values."""
    return [{"loc": [str(x) for x in e.get("loc", ())], "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in errors]
