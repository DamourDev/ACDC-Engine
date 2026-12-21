"""Central configuration for the ACDC Engine (Stage 1).

Single source of truth for season windows, enums, thresholds, cost parameters,
cache paths and dataset endpoints. Nothing here is a fitted/validated value
unless explicitly marked; placeholders are marked `configured` or
`PENDING_PARTNER_CALIBRATION`.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
PROCESSED_DIR = DATA_DIR / "processed"
LEGACY_RAINFALL_CSV = ROOT / "Rwanda Rainfall.csv"

# ---------------------------------------------------------------- seasons
# Canonical NISR seasons (month windows). Replaces conflicting week splits in
# mlops/retrain.py:421-423 and ACDC-Engine.ipynb cell 17.
# Nominal NISR windows: A: Sep-Feb, B: Mar-Jun, C: Jul-Sep.  September is nominally in both A and C;
# to keep a PARTITION of the calendar, September is ASSIGNED TO SEASON A (new agricultural year starts
# 1 Sep).  Effective assignment used everywhere:  A: Sep-Feb | B: Mar-Jun | C: Jul-Aug.
# SEASON_C_NOMINAL_END_MONTH documents the nominal Sep end of C.
SEASON_MONTHS = {
    "A": (9, 10, 11, 12, 1, 2),
    "B": (3, 4, 5, 6),
    "C": (7, 8),
}
SEASON_C_NOMINAL_END_MONTH = 9
# label = "<agri-year-start>/<yy>-<letter>", e.g. Sep 2023 -> "2023/24-A", Jul 2024 -> "2023/24-C"
SAS_2024_WINDOW = ("2023-09-01", "2024-09-30")
# Seasons whose data window ends before the season does (SAS window stops 2024-09-30 => only September of 2024/25-A).
PARTIAL_SEASONS = ("2024/25-A",)


def season_letter_for_date(d) -> str:
    """Canonical season letter of a date (September is in A)."""
    return next(letter for letter, months in SEASON_MONTHS.items() if d.month in months)


# ---------------------------------------------------------------- enums
# Rwanda's 30 districts (HDX cod-ab-rwa adm2_name spelling).
DISTRICTS = (
    "Nyarugenge", "Gasabo", "Kicukiro",
    "Nyanza", "Gisagara", "Nyaruguru", "Huye", "Nyamagabe", "Ruhango", "Muhanga", "Kamonyi",
    "Karongi", "Rutsiro", "Rubavu", "Nyabihu", "Ngororero", "Rusizi", "Nyamasheke",
    "Rulindo", "Gakenke", "Musanze", "Burera", "Gicumbi",
    "Rwamagana", "Nyagatare", "Gatsibo", "Kayonza", "Kirehe", "Ngoma", "Bugesera",
)
CROPS = ("maize", "beans", "irish_potato", "cassava", "sorghum", "rice", "wheat", "banana",
         "sweet_potato", "soybean", "other")
LOAN_CATEGORIES = ("seed", "fertilizer", "equipment", "labor", "working_capital", "other")
CHURN_EXCLUDED_REASONS = ("deceased", "moved", "sold_land", "planned_fallow")
TIERS = (1, 2, 3, 4)
DECISIONS = ("RECOMMEND", "MANUAL_REVIEW")

# ---------------------------------------------------------------- NDVI
# status: configured -- placeholders, NOT calibrated. Read from here, never hardcode in functions.
NDVI_THRESHOLDS = {
    "status": "configured",
    "bare_soil_max": 0.2,
    "sparse_veg_max": 0.4,
    "healthy_min": 0.6,
}
SCL_VALID_CLASSES = (4, 5)  # 4 vegetation, 5 not-vegetated (bare)
S2_NODATA = 0
S2_SCALE = 0.0001
S2_OFFSET = -0.1
S2_BASELINE_CUTOVER = "2022-01-25"  # PB 04.00: offset applies to scenes on/after this date

# Sentinel-2 scene selection: least-cloudy scenes per MGRS tile per calendar month.
S2_MAX_SCENES_DEFAULT = 2
S2_MAX_SCENES_BY_SEASON = {"2023/24-B": 4}  # Season B (Mar-Jun 2024) had the most cloud gaps
S2_RETRY_ATTEMPTS = 3
S2_RETRY_BACKOFF_S = 2.0       # exponential: 2s, 4s, ...
S2_SCENE_TIMEOUT_S = 240       # wall-clock guard per scene across attempts

# ---------------------------------------------------------------- cost cutoff
# PENDING_PARTNER_CALIBRATION: no default value is shipped. Provide via env.
def _env_float(name: str):
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else None

COST_PARAMS_STATUS = "PENDING_PARTNER_CALIBRATION"
MARGIN = _env_float("ACDC_MARGIN")  # per-loan expected margin (None until calibrated)
LOSS = _env_float("ACDC_LOSS")      # per-default expected loss (None until calibrated)
# tier cutoffs besides the cost cutoff (also pending calibration)
MED_CUTOFF = _env_float("ACDC_MED_CUTOFF")
CHURN_CUTOFF = _env_float("ACDC_CHURN_CUTOFF")

# ---------------------------------------------------------------- model bundles (Phase 3)
# Bump when the on-disk layout changes; the writer (src/train.py) and loader (src/scoring.py) must agree.
BUNDLE_SCHEMA_VERSION = "1"
STEEP_SLOPE_DEG = 20.0  # status: configured
# promotion / serving gates (status: configured)
ECE_MAX = 0.05
FAIRNESS_MIN_RATIO = 0.80
LEAKAGE_AUC = 0.90


def env_flag(name: str) -> bool:
    """Only an explicit "true" switches a flag on (read at call time)."""
    return (os.environ.get(name) or "").strip().lower() == "true"


# ---------------------------------------------------------------- endpoints
DATA_GOV_RW_API = "https://api.data.gov.rw/api/v1/datasets/public"
DATA_GOV_RW_COLLECTION = "https://data.gov.rw/collections/360cab66-ac0e-4aa0-9c5e-43c52d0bf0a"
SAS_2024_SCHEMA = "sas_2024"
SAS_2024_CONFIRMED_UUIDS = {
    "413ab27d-fea1-44cf-b1d9-c653ad4a6038": "Season A Practices",
    "ace89ac4-e43d-422a-880a-215a086ce6da": "Season C Practices",
    "f1fe0aa2-fbb5-4945-a4d7-796cd3703d00": "Season C Production",
}
# download requires attribution details (read from env; never hardcoded / never sent unless set)
DATA_GOV_RW_DOWNLOAD_ENV = ("DATAGOVRW_NAME", "DATAGOVRW_EMAIL", "DATAGOVRW_PHONE",
                            "DATAGOVRW_USAGE_TYPE", "DATAGOVRW_PURPOSES")
HDX_PACKAGE_URL = "https://data.humdata.org/api/3/action/package_show?id=cod-ab-rwa"
CHIRPS_INDEX_URL = "https://data.source.coop/wfp/chirps-sat-daily/collection.geoparquet"
CHIRPS_PRELIM_PREFIX = "https://data.source.coop/wfp/chirps-sat-daily-prelim/"
CHIRPS_NODATA = -9999.0
STAC_URL = "https://earth-search.aws.element84.com/v1"
S2_COLLECTION = "sentinel-2-c1-l2a"
# Copernicus DEM GLO-30 (AWS Open Data, eu-central-1, no account). Tiles resolved from tileList.txt.
DEM_BUCKET_URL = "https://copernicus-dem-30m.s3.amazonaws.com"
DEM_SOURCE = "Copernicus GLO-30 DEM (AWS Open Data copernicus-dem-30m)"
DEM_AVAILABLE_AT = "2000-01-01"  # configured: static terrain, treated as always available for point-in-time gates
DEM_SOURCE_AREA_PROXY = "area_proxy_dem"
DEM_SOURCE_PARCEL = "parcel_dem"
DEM_SOURCE_MISSING = "missing"
# public Rwanda bbox (lon_min, lat_min, lon_max, lat_max); the only extent sent to external services
RWANDA_BBOX = (28.8, -2.9, 30.95, -1.0)

# CHIRPS windows
CHIRPS_BASELINE_WINDOW = ("2018-09-01", "2023-08-31")  # 5 agri years preceding SAS 2024
CHIRPS_CROSSCHECK_WINDOW = ("2000-01-01", "2014-12-31")

# ---------------------------------------------------------------- feature review thresholds
# status: configured (not calibrated)
IYDM_REVIEW_ABS_Z = 2.0
IYDM_MIN_GROUP_SIZE = 5

# ---------------------------------------------------------------- published data (GitHub Releases)
GITHUB_REPO = "DamourDev/ACDC-Engine"
DEFAULT_DATA_RELEASE_TAG = "data-v2"  # data-v1 kept as fallback (set ACDC_DATA_RELEASE_TAG=data-v1)
DATA_RELEASE_TAG = os.environ.get("ACDC_DATA_RELEASE_TAG") or DEFAULT_DATA_RELEASE_TAG
RELEASE_BASE_URL = os.environ.get("ACDC_DATA_URL") or \
    f"https://github.com/{GITHUB_REPO}/releases/download/{DATA_RELEASE_TAG}"
# logical name -> published file name (anything not listed is "<name>.parquet")
PROCESSED_EXTRA_FILES = {
    "quality_report": "quality_report.json",
    "chirps_vs_legacy_summary": "chirps_vs_legacy_summary.json",
    "sas_2024_resolution": "sas_2024_resolution.csv",
}

# ---------------------------------------------------------------- applicant enums (API contract)
GENDERS = ("Male", "Female")
EDUCATION_LEVELS = ("Bachelors", "High School", "Masters", "PhD")
EMPLOYMENT_TYPES = ("Salaried", "Self-Employed", "Unemployed")
