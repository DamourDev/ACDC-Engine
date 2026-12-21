"""Single scoring engine shared by api/main.py and dashboard/app.py.

The shipped artefacts were trained on a US `LoanApproved` target. They are NOT a default-risk or
churn model, so in LEGACY_PROTOTYPE mode p_default / p_churn / tier stay None and every applicant
goes to MANUAL_REVIEW. RECOMMEND needs a calibrated scorer AND a configured policy.
"""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Optional

import joblib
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
STEEP_SLOPE_DEG = 20.0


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


class ScoringEngine:
    def __init__(self, policy: Optional[PolicyConfig] = None, model_dir: Path = MODEL_DIR,
                 slopes: Optional[dict] = None, scorer: Optional[Callable] = None,
                 scorer_version: Optional[str] = None):
        """scorer(profile_dict) -> (p_default, p_churn) is a calibrated model (tests inject one)."""
        model_path, metrics_path = Path(model_dir) / "xgb_model.joblib", Path(model_dir) / "metrics.joblib"
        # verify BEFORE unpickling
        model_sha = _verified_sha(model_path, "ACDC_MODEL_SHA256")
        metrics_sha = _verified_sha(metrics_path, "ACDC_METRICS_SHA256")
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

    @property
    def policy_status(self) -> str:
        return "POLICY_UNCONFIGURED" if self.policy.cutoff() is None else "POLICY_CONFIGURED"

    @property
    def slopes(self) -> dict:
        if self._slopes is None:
            self._slopes = load_district_slopes()
        return self._slopes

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
            p_default, p_churn = self.scorer(p)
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
