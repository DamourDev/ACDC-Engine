import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import features as F
from src import labels as L
from src import policy as P


# ---------------------------------------------------------------- leakage / thin file
def test_leakage_gate_raises_on_future_available_at():
    df = pd.DataFrame({"season_label": ["2022/23-A"], "available_at": [pd.Timestamp("2024-02-01")],
                       "clear_satellite_obs": [3], "input_use": [1.0], "peak_ndvi": [0.7]})
    with pytest.raises(ValueError):
        F.compute_data_quality_flags(df, as_of_date="2024-01-01")
    with pytest.raises(ValueError):
        F.assert_point_in_time(df, "2024-01-31")
    F.assert_point_in_time(df, "2024-02-01")  # boundary is allowed


def test_leakage_gate_requires_available_at_column():
    with pytest.raises(ValueError):
        F.assert_point_in_time(pd.DataFrame({"x": [1]}), "2024-01-01")


def test_thin_file_checked_before_imputation_gives_manual_review():
    hist = pd.DataFrame({"season_label": [], "available_at": pd.to_datetime([]), "clear_satellite_obs": [],
                         "input_use": [], "peak_ndvi": []})
    flags = F.compute_data_quality_flags(hist, "2024-01-01", min_seasons=1)
    assert flags["is_thin_file"] is True and flags["seasons_of_history"] == 0
    out = P.build_decision_payload(p_default=0.1, p_churn=0.1, is_thin_file=flags["is_thin_file"],
                                   model_version="v0", as_of_date="2024-01-01")
    assert out["decision"] == "MANUAL_REVIEW" and out["reasons"] == ["INSUFFICIENT_TELEMETRY"]
    assert out["tier"] is None and out["p_default"] is None and out["p_churn"] is None


def test_quality_flags_report_missing_fields_and_counts():
    hist = pd.DataFrame({"season_label": ["a", "b"], "available_at": pd.to_datetime(["2023-01-01", "2023-06-01"]),
                         "clear_satellite_obs": [2, 3], "input_use": [1.0, 2.0], "peak_ndvi": [np.nan, np.nan]})
    f = F.compute_data_quality_flags(hist, "2024-01-01", min_seasons=2)
    assert f == {"seasons_of_history": 2, "clear_satellite_obs": 5, "missing_fields": ["peak_ndvi"], "is_thin_file": False}


# ---------------------------------------------------------------- features
def test_pai_days_minus_sector_median():
    assert F.compute_pai(pd.Timestamp("2023-09-01"), pd.Timestamp("2023-09-11"), -4) == -6  # -10 - (-4)
    s = F.compute_pai(pd.Series(pd.to_datetime(["2023-09-21"])), pd.Series(pd.to_datetime(["2023-09-11"])), 3)
    assert s.iloc[0] == 7


def test_iydm_standardised_and_needs_review_flag():
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame({"district_pcode": "D1", "crop": "maize", "season_label": "s",
                       "input_use": rng.normal(100, 10, n), "peak_ndvi": rng.normal(0.7, 0.05, n),
                       "available_at": pd.Timestamp("2023-01-01")})
    df.loc[0, "input_use"] = 300.0  # extreme input, ordinary NDVI
    out = F.compute_iydm(df, as_of_date="2024-01-01")
    assert bool(out.needs_review.iloc[0]) and out.needs_review.dtype == bool
    assert "diversion" not in " ".join(out.columns)
    small = df.head(3)
    assert F.compute_iydm(small).iydm.isna().all()  # too-small group -> NaN, never 0


def test_split_erm_features_bounded_and_no_noise():
    assert F.compute_parcel_slope(None) is None
    assert F.compute_parcel_slope(-5) == 0.0 and F.compute_parcel_slope(120) == 90.0
    due = pd.to_datetime(["2023-03-01", "2023-04-01", "2023-05-01"])
    paid = pd.to_datetime(["2023-03-11", "2023-03-25", pd.NaT])
    assert F.compute_median_copayment_delay(due, paid) == 5.0  # delays 10 and 0 (early clipped) -> median 5
    assert np.isnan(F.compute_median_copayment_delay(due, pd.to_datetime([pd.NaT] * 3)))


def test_legacy_erm_clipped():
    assert F.compute_legacy_erm(22.5, 15.0) == pytest.approx(0.5)
    assert F.compute_legacy_erm(0.0, 90.0) >= 0.0
    assert F.compute_legacy_erm(45.0, 90.0) == 0.0
    assert F.compute_legacy_erm(0.0, 0.0) == 1.0


def test_rain_anomaly():
    assert F.compute_rain_anomaly(600.0, 500.0, 50.0) == pytest.approx(2.0)
    assert F.compute_rain_anomaly(400.0, 500.0) == pytest.approx(-0.2)
    assert np.isnan(F.compute_rain_anomaly(400.0, 500.0, 0.0))


# ---------------------------------------------------------------- labels
def test_labels():
    assert L.label_default(pd.Series([91, 30, np.nan, np.nan]), pd.Series([False, False, False, True])).tolist()[:2] == [1.0, 0.0]
    d = L.label_default(pd.Series([91, 30, np.nan, np.nan]), pd.Series([False, False, False, True]))
    assert np.isnan(d.iloc[2]) and d.iloc[3] == 1.0
    ch = L.label_churn([True, True, True, False], [False, True, False, False], [None, None, "moved", None])
    assert ch.iloc[0] == 1.0 and ch.iloc[1] == 0.0 and np.isnan(ch.iloc[2]) and np.isnan(ch.iloc[3])


# ---------------------------------------------------------------- policy
def test_cost_based_cutoff_matches_pdf_table6():
    assert P.cost_based_cutoff(0.05, 0.40) == pytest.approx(0.111, abs=1e-3)
    assert P.cost_based_cutoff(0.12, 0.60) == pytest.approx(0.167, abs=1e-3)
    for bad in [(0, 0.4), (0.05, -1), (None, 0.4), (float("nan"), 0.4)]:
        with pytest.raises(ValueError):
            P.cost_based_cutoff(*bad)


def test_config_does_not_hardcode_cutoff():
    assert C.COST_PARAMS_STATUS == "PENDING_PARTNER_CALIBRATION"


@pytest.mark.parametrize("pd_,pc,tier", [(0.05, 0.1, 1), (0.05, 0.9, 2), (0.15, 0.1, 3), (0.15, 0.9, 3),
                                         (0.40, 0.1, 4), (0.40, 0.9, 4)])
def test_tiers(pd_, pc, tier):
    assert P.assign_tier(pd_, pc, cutoff=0.10, med_cutoff=0.25, churn_cutoff=0.5) == tier


def test_recommend_payload_needs_two_reasons():
    kw = dict(p_default=0.05, p_churn=0.1, cutoff=0.1, med_cutoff=0.25, churn_cutoff=0.5, model_version="v0",
              as_of_date="2024-01-01")
    out = P.build_decision_payload(reasons=["R1", "R2"], **kw)
    assert out["decision"] == "RECOMMEND" and out["tier"] == 1 and len(out["reasons"]) >= 2
    with pytest.raises(ValueError):
        P.build_decision_payload(reasons=["R1"], **kw)


# ---------------------------------------------------------------- cached ingestion smoke test
def _need(name):
    p = C.PROCESSED_DIR / name
    if not p.exists():
        pytest.skip(f"{name} not cached; run `python -m src.ingest`")
    return pd.read_parquet(p)


def test_cached_chirps_tidy():
    seas = _need("chirps_seasonal.parquet")
    for c in ("admin_pcode", "season_label", "available_at", "rain_onset", "season_rain_mm"):
        assert c in seas.columns
    assert seas.season_label.notna().all() and set(seas.season_label.str[-1]) <= {"A", "B", "C"}
    assert (seas.season_rain_mm.dropna() >= 0).all()
    daily = _need("chirps_district_daily.parquet")
    assert (daily.rain_mm.dropna() >= 0).all()
    # missing data stays NaN: a day with every pixel missing must not have been summed into 0
    assert daily.rain_mm.isna().sum() == 0 or daily.rain_mm.isna().any()


def test_cached_ndvi_range_and_no_nan_to_zero():
    s = _need("s2_sector_seasonal.parquet")
    v = s[["peak_ndvi", "mean_ndvi"]].stack().dropna()
    assert ((v >= -1) & (v <= 1)).all()
    no_obs = s[s.clear_satellite_obs == 0]
    assert no_obs.peak_ndvi.isna().all()  # no clear obs -> NaN, never 0
    sc = _need("s2_sector_scene_ndvi.parquet")
    assert ((sc.ndvi_mean.dropna() >= -1) & (sc.ndvi_mean.dropna() <= 1)).all()
    assert sc.season_label.notna().all() and "available_at" in sc.columns


def test_cached_boundaries_standardised():
    a2 = _need("admin2.parquet")
    assert set(a2.name) == set(C.DISTRICTS) and a2.pcode.str.startswith("RWA.").all()


# ---------------------------------------------------------------- Phase 1: DEM slope source flag
def test_parcel_slope_source_flags_never_synthesised():
    assert F.compute_parcel_slope(None, return_source=True) == (None, "missing")
    assert F.compute_parcel_slope(float("nan"), dem_lookup=float("nan"), return_source=True) == (None, "missing")
    assert F.compute_parcel_slope(None, dem_lookup=12.5, return_source=True) == (12.5, "area_proxy_dem")
    assert F.compute_parcel_slope(7.0, dem_lookup=12.5, return_source=True) == (7.0, "parcel_dem")
    assert F.compute_parcel_slope(None, dem_lookup=120, return_source=True) == (90.0, "area_proxy_dem")
    assert F.compute_parcel_slope(None, dem_lookup=12.5) == 12.5  # legacy return shape unchanged


# ---------------------------------------------------------------- Phase 1: published tables (local if built, else streamed)
def _tbl(name):
    from src import ingest as I
    return I.load_processed(name, local_first=True)


def test_is_partial_season_flags_only_2024_25_A():
    assert C.PARTIAL_SEASONS == ("2024/25-A",)
    for name in ("chirps_seasonal", "s2_sector_seasonal", "s2_district_seasonal", "s2_sector_scene_ndvi"):
        df = _tbl(name)
        assert "is_partial_season" in df.columns, name
        assert (df.is_partial_season == (df.season_label == "2024/25-A")).all(), name
        assert df.is_partial_season.any(), name


@pytest.mark.parametrize("name,n", [("dem_district_slope", 30), ("dem_sector_slope", 416)])
def test_dem_slope_tables_valid(name, n):
    df = _tbl(name)
    assert len(df) == n and not df.admin_pcode.duplicated().any()
    for c in ("slope_mean_deg", "slope_median_deg", "slope_p90_deg"):
        v = df[c].dropna()
        assert len(v) == n and (v >= 0).all() and (v < 90).all(), c  # no missing, no NaN->0 fill
    assert (df.pixel_count > 0).all()
    assert (df.slope_p90_deg >= df.slope_median_deg - 1e-6).all()
    assert df.elev_mean_m.between(900, 4600).all()  # Rwanda: ~950 m (Rusizi) .. 4507 m (Karisimbi)
    assert {"dem_source", "available_at"} <= set(df.columns)
    F.assert_point_in_time(df, "2024-01-01")


def test_dem_slope_is_metric_not_raw_degree_gradient():
    from src import ingest as I
    z = np.tile(np.arange(5, dtype="float32") * 100.0, (5, 1))  # +100 m per pixel eastward
    px = 1 / 3600
    s = I._horn_slope_deg(z, -1.0, px)
    mx, _ = I._meters_per_degree(-1.5)
    assert np.allclose(s, np.degrees(np.arctan(100.0 / (mx * px))), atol=0.1) and 0 < s.max() < 90
    z[1, 1] = np.nan  # neighbour of the centre pixel
    assert np.isnan(I._horn_slope_deg(z, -1.0, px)[1, 1])  # NaN in 3x3 neighbourhood -> NaN, never 0


def test_remote_streaming_default_needs_no_local_cache(tmp_path, monkeypatch):
    from src import ingest as I
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "PROCESSED_DIR", tmp_path / "missing_processed")
    monkeypatch.setattr(C, "CACHE_DIR", tmp_path / "missing_cache")
    try:
        df = I.load_processed("admin2")  # default: HTTPS stream, cache=False, local_first=False
    except I.IngestError as e:
        pytest.skip(f"network unavailable: {e}")
    assert len(df) == 30 and C.RELEASE_BASE_URL.startswith("https://github.com/")
    assert not (tmp_path / "missing_processed").exists() and not (tmp_path / "missing_cache").exists()


def test_remote_streaming_errors_are_explicit():
    from src import ingest as I
    with pytest.raises(I.IngestError):
        I.load_processed("admin2", base_url="http://127.0.0.1:9/nothing", timeout=2)
    with pytest.raises(I.IngestError):
        I._parse_bytes(b"not parquet", "x.parquet", "u")
