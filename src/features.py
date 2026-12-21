"""Shared, pure, deterministic, point-in-time-safe feature functions (PDF pp.6-7, Table 4).

Every function that consumes dated evidence takes `as_of_date` and refuses
(ValueError) rows whose `available_at` is later than it. No randomness here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def assert_point_in_time(df: pd.DataFrame, as_of_date, col: str = "available_at") -> None:
    """Leakage gate: raise ValueError if any row became available after `as_of_date`."""
    if col not in df.columns:
        raise ValueError(f"leakage gate: column '{col}' is required to prove point-in-time safety")
    avail = pd.to_datetime(df[col], errors="coerce")
    if avail.isna().any():
        raise ValueError(f"leakage gate: {int(avail.isna().sum())} rows have unparseable/missing '{col}'")
    late = avail > pd.Timestamp(as_of_date)
    if late.any():
        raise ValueError(f"leakage gate: {int(late.sum())} rows have {col} > as_of_date {pd.Timestamp(as_of_date).date()}")


def compute_pai(purchase_date, expected_rain_onset, sector_median_days):
    """PAI = (purchase_date - expected_rain_onset) in days, minus the sector median of that gap.
    Negative = bought earlier than the sector norm. Inputs: scalars or aligned Series."""
    gap = (pd.to_datetime(purchase_date) - pd.to_datetime(expected_rain_onset))
    days = gap.dt.days if isinstance(gap, pd.Series) else gap.days if not pd.isna(gap) else np.nan
    return days.astype("float64") - sector_median_days if isinstance(days, pd.Series) else days - sector_median_days


def compute_iydm(df: pd.DataFrame, input_use: str = "input_use", peak_ndvi: str = "peak_ndvi",
                 group_cols=("district_pcode", "crop", "season_label"), as_of_date=None) -> pd.DataFrame:
    """IYDM = z(input use) - z(peak NDVI) within (district, crop, season) of PAST seasons.
    Returns columns iydm, needs_review. A gap means 'needs review', never 'diversion'.
    Groups smaller than config.IYDM_MIN_GROUP_SIZE or with zero variance give NaN (not 0)."""
    if as_of_date is not None:
        assert_point_in_time(df, as_of_date)
    g = df.groupby(list(group_cols), dropna=False)

    def z(col):
        mu, sd, n = g[col].transform("mean"), g[col].transform("std"), g[col].transform("count")
        out = (df[col] - mu) / sd.where(sd > 0)
        return out.where(n >= C.IYDM_MIN_GROUP_SIZE)

    iydm = z(input_use) - z(peak_ndvi)
    return pd.DataFrame({"iydm": iydm, "needs_review": iydm.abs() > C.IYDM_REVIEW_ABS_Z}, index=df.index)


def compute_median_copayment_delay(due_dates, paid_dates) -> float:
    """Median days paid after due date (early payments count as 0; unpaid/NaT excluded).
    Non-negative; NaN when no paid instalments exist."""
    d = (pd.to_datetime(pd.Series(paid_dates)).reset_index(drop=True)
         - pd.to_datetime(pd.Series(due_dates)).reset_index(drop=True)).dt.days
    d = d.dropna().clip(lower=0)
    return float(d.median()) if len(d) else float("nan")


def compute_parcel_slope(slope_deg=None, max_deg: float = 90.0, dem_lookup=None, return_source: bool = False):
    """Parcel slope in degrees, bounded to [0, max_deg].

    Precedence: `slope_deg` (a parcel-level DEM value)           -> source "parcel_dem"
                `dem_lookup` (district/sector slope_mean_deg)    -> source "area_proxy_dem"
                neither / NaN                                    -> None, source "missing"
    Never synthesised (no random noise). With return_source=True returns (value, source)."""
    def _clean(v):
        if v is None or pd.isna(v):
            return None
        return float(min(max(float(v), 0.0), max_deg))

    if isinstance(slope_deg, pd.Series):  # vectorised parcel values; no source flag per row
        out = slope_deg.clip(lower=0.0, upper=max_deg)
        return (out, C.DEM_SOURCE_PARCEL) if return_source else out
    val, src = _clean(slope_deg), C.DEM_SOURCE_PARCEL
    if val is None:
        val, src = _clean(dem_lookup), C.DEM_SOURCE_AREA_PROXY
    if val is None:
        src = C.DEM_SOURCE_MISSING
    return (val, src) if return_source else val


CONTEXT_TABLES = ("admin2", "dem_district_slope", "chirps_seasonal", "s2_district_seasonal")
CONTEXT_FEATURES = ("season_rain_mm", "peak_ndvi", "mean_ndvi", "slope_deg")


def resolve_district_season_features(district, context: dict, season=None, as_of_date=None) -> dict:
    """District + season context from the published tables, identical for training and serving.

    `season` is a letter ("A"/"B"/"C") or a label ("2023/24-A"); omitted, the letter comes from
    `as_of_date`. A letter selects the latest complete season of that letter (partial only if nothing
    else exists). With `as_of_date`, rows with available_at later than it are never used.
    Gaps stay NaN (never 0). `context` holds the CONTEXT_TABLES DataFrames."""
    if season is None:
        if as_of_date is None:
            raise ValueError("season or as_of_date is required")
        season = C.season_letter_for_date(pd.Timestamp(as_of_date))
    letter = season[-1]
    out = {name: np.nan for name in CONTEXT_FEATURES}
    out.update(season_label=None if len(season) == 1 else season, is_partial_season=False,
               slope_source=C.DEM_SOURCE_MISSING)
    admin = context["admin2"]
    match = admin.loc[admin["district"] == district, "pcode"]
    if match.empty:
        return out
    pcode = match.iloc[0]

    def usable(table, key):
        rows = table[table[key] == pcode]
        if as_of_date is not None and "available_at" in rows:
            rows = rows[pd.to_datetime(rows["available_at"]) <= pd.Timestamp(as_of_date)]
        return rows

    rain = context["chirps_seasonal"]
    rain = usable(rain[rain["admin_level"] == "district"], "admin_pcode")
    s2 = usable(context["s2_district_seasonal"], "district_pcode")
    if out["season_label"] is None:
        labels = sorted({v for t in (rain, s2) for v in t["season_label"] if v.endswith(letter)})
        complete = [v for v in labels if v not in C.PARTIAL_SEASONS]
        out["season_label"] = (complete or labels or [None])[-1]
    label = out["season_label"]
    if label is not None:
        out["is_partial_season"] = label in C.PARTIAL_SEASONS
        for table, columns in ((rain, ("season_rain_mm",)), (s2, ("peak_ndvi", "mean_ndvi"))):
            row = table[table["season_label"] == label]
            if len(row):
                for col in columns:
                    out[col] = float(row[col].iloc[0]) if pd.notna(row[col].iloc[0]) else np.nan
    dem = usable(context["dem_district_slope"], "admin_pcode")
    slope, source = compute_parcel_slope(dem_lookup=dem["slope_mean_deg"].iloc[0] if len(dem) else None,
                                         return_source=True)
    out["slope_deg"], out["slope_source"] = (np.nan if slope is None else slope), source
    return out


def compute_legacy_erm(slope, delay) -> float:
    """COMPATIBILITY ONLY (tests/test_logic.py). Blended ERM is NOT a model feature.
    1 - (0.4*slope/45 + 0.6*delay/30), clipped to [0, 1]."""
    v = 1.0 - (0.4 * (slope / 45.0) + 0.6 * (delay / 30.0))
    return float(np.clip(v, 0.0, 1.0))


def compute_rain_anomaly(season_rain_mm, district_long_run_mean_mm, district_long_run_std_mm=None):
    """z-score if a std is supplied (and > 0), else fractional departure from the mean.
    NaN where the mean/std is missing or non-positive."""
    x = pd.Series(season_rain_mm, dtype="float64")
    mean = pd.Series(district_long_run_mean_mm, dtype="float64")
    denom = mean if district_long_run_std_mm is None else pd.Series(district_long_run_std_mm, dtype="float64")
    out = ((x - mean) / denom.where(denom > 0)) if len(denom) else x
    if all(np.isscalar(v) for v in (season_rain_mm, district_long_run_mean_mm, district_long_run_std_mm) if v is not None):
        return float(out.iloc[0])
    return out


def compute_data_quality_flags(history_df: pd.DataFrame, as_of_date, min_seasons: int = 1,
                               required_fields=("input_use", "peak_ndvi")) -> dict:
    """Computed BEFORE any imputation. history_df: one row per past season with columns
    season_label, available_at, clear_satellite_obs and the required fields."""
    assert_point_in_time(history_df, as_of_date)
    seasons = int(history_df["season_label"].nunique()) if "season_label" in history_df else 0
    clear = int(history_df["clear_satellite_obs"].fillna(0).sum()) if "clear_satellite_obs" in history_df else 0
    missing = [f for f in required_fields if f not in history_df.columns or history_df[f].isna().all()]
    return {"seasons_of_history": seasons, "clear_satellite_obs": clear, "missing_fields": missing,
            "is_thin_file": seasons < min_seasons}
