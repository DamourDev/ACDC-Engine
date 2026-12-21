"""Label schema + pure label builders. NO synthetic labels are generated here.

Real model training awaits a partner-lender extract (loan-level repayment history and
season-t+1 activity). Labels are known only AFTER the scoring date and must never be features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

DEFAULT_DPD_THRESHOLD = 90

LABEL_SCHEMA = {
    "farmer_id": "str", "season_label": "str (credit season t)", "as_of_date": "datetime64",
    "dpd_max": "float (max days past due, season t loan)", "written_off": "bool",
    "had_credit_t": "bool", "active_t_plus_1": "bool", "excluded_reason": "str|None in config.CHURN_EXCLUDED_REASONS",
}


def label_default(dpd_90_flag_or_days, written_off):
    """1 if >90 days past due OR written off (season t), else 0. Missing DPD with no write-off -> NaN (not 0).
    dpd input: days (numeric) or a boolean 90+ flag. Accepts scalars or Series."""
    raw = pd.Series(dpd_90_flag_or_days)
    is_flag = raw.dtype == bool
    dpd = pd.to_numeric(raw, errors="coerce").astype("float64")
    wo = pd.Series(written_off, index=raw.index).fillna(False).astype(bool)
    hit = (dpd == 1) if is_flag else (dpd > DEFAULT_DPD_THRESHOLD)
    out = pd.Series(np.where(hit | wo, 1.0, np.where(dpd.isna(), np.nan, 0.0)), index=dpd.index)
    return out


def label_churn(had_credit_t, active_t_plus_1, excluded_reason=None):
    """Season t -> t+1. 1 = had credit in t and NOT active in t+1; 0 = active in t+1;
    NaN = not eligible (no credit in t, or excluded: deceased/moved/sold_land/planned_fallow)."""
    had = pd.Series(had_credit_t).astype(bool)
    act = pd.Series(active_t_plus_1).astype(bool)
    ex = pd.Series(excluded_reason, index=had.index) if excluded_reason is not None else pd.Series(None, index=had.index, dtype=object)
    excluded = ex.isin(C.CHURN_EXCLUDED_REASONS)
    out = pd.Series(np.where(~act, 1.0, 0.0), index=had.index)
    return out.where(had & ~excluded)
