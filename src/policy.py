"""Policy layer (PDF p.7, Tables 5-6): cutoffs, tiers, decision payload. Pure; no FastAPI."""
from __future__ import annotations

from datetime import date as _date

from . import config as C

TIER_ACTIONS = {
    1: "Standard offer",
    2: "Standard offer plus retention contact",
    3: "Smaller or restructured loan, insurance, officer check",
    4: "Human review; no automatic decline",
}


def cost_based_cutoff(margin, loss) -> float:
    """Highest acceptable default risk = margin / (margin + loss); both are shares of loan amount."""
    for name, v in (("margin", margin), ("loss", loss)):
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v <= 0 or v == float("inf"):
            raise ValueError(f"{name} must be a positive finite number (got {v!r}); calibrate with partner lender")
    return margin / (margin + loss)


def assign_tier(p_default, p_churn, cutoff, med_cutoff, churn_cutoff) -> int:
    """Table 5. Low default (< cutoff): Tier 1 if churn low else Tier 2. Medium (cutoff..med_cutoff): Tier 3.
    High (>= med_cutoff): Tier 4."""
    if not (0.0 <= cutoff <= med_cutoff <= 1.0):
        raise ValueError("require 0 <= cutoff <= med_cutoff <= 1")
    for n, v in (("p_default", p_default), ("p_churn", p_churn)):
        if v is None or not (0.0 <= v <= 1.0):
            raise ValueError(f"{n} must be in [0, 1]")
    if p_default >= med_cutoff:
        return 4
    if p_default >= cutoff:
        return 3
    return 2 if p_churn >= churn_cutoff else 1


def build_decision_payload(p_default=None, p_churn=None, is_thin_file=False, reasons=None, cutoff=None,
                           med_cutoff=None, churn_cutoff=None, model_version=None, as_of_date=None) -> dict:
    """Thin file -> MANUAL_REVIEW (checked first, before any score is used). Else RECOMMEND with >=2 reason codes."""
    as_of = str(as_of_date or _date.today())
    if is_thin_file:
        return {"decision": "MANUAL_REVIEW", "tier": None, "p_default": None, "p_churn": None,
                "reasons": ["INSUFFICIENT_TELEMETRY"], "model_version": model_version, "as_of_date": as_of}
    reasons = list(reasons or [])
    if len(reasons) < 2:
        raise ValueError("a RECOMMEND decision needs >= 2 reason codes")
    if not model_version:
        raise ValueError("model_version is required")
    tier = assign_tier(p_default, p_churn, cutoff, med_cutoff, churn_cutoff)
    return {"decision": "RECOMMEND", "tier": tier, "action": TIER_ACTIONS[tier], "p_default": float(p_default),
            "p_churn": float(p_churn), "reasons": reasons, "model_version": model_version, "as_of_date": as_of}
