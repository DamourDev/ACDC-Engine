"""ACDC-Engine pilot dashboard.  Run:  streamlit run dashboard/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", encoding="utf-8")

import pandas as pd
import streamlit as st

from mlops.drift import detect_drift
from src.ingest import load_processed
from src.scoring import INPUT_FIELDS, ScoringEngine

st.set_page_config(page_title="ACDC-Engine — Portfolio Risk Dashboard", page_icon="🌾", layout="wide")

NUMERIC = ["Age", "Income", "LoanAmount", "CreditScore", "YearsExperience",
           "SeasonA_Transactions", "SeasonB_Transactions", "SeasonC_Transactions"]


@st.cache_resource(show_spinner="Loading scoring engine…")
def get_engine() -> ScoringEngine:
    return ScoringEngine()


@st.cache_data(show_spinner="Streaming Rwanda context tables…", ttl=3600)
def load_context() -> dict:
    return {n: load_processed(n, cache=True) for n in
            ("admin2", "dem_district_slope", "chirps_seasonal", "s2_district_seasonal")}


def district_table(ctx: dict, include_partial: bool) -> pd.DataFrame:
    rain, s2 = ctx["chirps_seasonal"], ctx["s2_district_seasonal"]
    rain = rain[rain["admin_level"] == "district"]
    if not include_partial:
        rain, s2 = rain[~rain["is_partial_season"]], s2[~s2["is_partial_season"]]
    out = rain[["admin_pcode", "season_label", "season_rain_mm", "rain_onset"]].merge(
        s2[["district_pcode", "season_label", "peak_ndvi", "mean_ndvi"]].rename(
            columns={"district_pcode": "admin_pcode"}), on=["admin_pcode", "season_label"], how="outer")
    out = out.merge(ctx["dem_district_slope"][["admin_pcode", "slope_mean_deg"]], on="admin_pcode", how="left")
    out = out.merge(ctx["admin2"][["pcode", "district"]], left_on="admin_pcode", right_on="pcode", how="left")
    out["slope_source"] = "area_proxy_dem"
    cols = ["district", "season_label", "season_rain_mm", "rain_onset", "peak_ndvi", "mean_ndvi",
            "slope_mean_deg", "slope_source"]
    return out[cols].sort_values(["district", "season_label"]).reset_index(drop=True)


def score_portfolio(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c in INPUT_FIELDS]
    rows = [{k: v for k, v in r.items() if pd.notna(v)} for r in df[cols].to_dict("records")]
    results = pd.DataFrame(get_engine().score_batch(rows))
    results["reasons"] = results.get("reasons", pd.Series(index=results.index, dtype=object)).map(
        lambda v: "; ".join(v) if isinstance(v, list) else "")
    if "error" in results:
        bad = results["error"].notna()
        results.loc[bad, "decision"] = "MANUAL_REVIEW"
        results.loc[bad, "reasons"] = results.loc[bad, "error"].map(
            lambda e: e["code"] + ": " + ", ".join(".".join(d["loc"]) for d in e["details"]))
        results = results.drop(columns="error")
    return pd.concat([df.reset_index(drop=True), results.drop(columns="row_index")], axis=1)


def csv_button(label: str, df: pd.DataFrame, name: str):
    st.download_button(label, data=df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv")


engine = get_engine()
st.title("🌾 ACDC-Engine — Portfolio Risk Dashboard")
if engine.model_status == "LEGACY_PROTOTYPE":
    st.warning("**LEGACY_PROTOTYPE** · **CHURN_MODEL_PENDING** — the loaded model was trained on a non-Rwandan "
               "loan-approval target. No default or churn risk is reported and every applicant is routed to "
               "MANUAL_REVIEW.")
if engine.policy_status == "POLICY_UNCONFIGURED":
    st.info("**POLICY_UNCONFIGURED** — margin, loss and cutoffs are pending partner calibration.")

uploaded = st.file_uploader("📂 Upload loan portfolio CSV", type=["csv"])
portfolio = pd.read_csv(uploaded, encoding="utf-8") if uploaded is not None else None
scored = score_portfolio(portfolio) if portfolio is not None and len(portfolio) else None

tab_port, tab_queue, tab_district, tab_drift = st.tabs(
    ["Portfolio", "Manual Review Queue", "District Climate & Terrain", "Drift Monitor"])

with tab_port:
    if scored is None:
        st.info("Upload a CSV to get started. Columns: " + ", ".join(INPUT_FIELDS))
    else:
        tier = scored.get("tier", pd.Series(index=scored.index, dtype=float))
        churn = scored.get("p_churn", pd.Series(index=scored.index, dtype=float))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Active", f"{len(scored):,}")
        c2.metric("MANUAL_REVIEW", f"{(scored['decision'] == 'MANUAL_REVIEW').sum():,}")
        c3.metric("Tier 3–4", f"{tier.isin([3, 4]).sum():,}")
        c4.metric("Churn Pending", f"{churn.isna().sum():,}")
        st.dataframe(scored, width="stretch", height=500)
        csv_button("⬇️ Download scored portfolio", scored, "acdc_scored.csv")

with tab_queue:
    if scored is None:
        st.info("Upload a CSV to see the queue.")
    else:
        queue = scored[scored["decision"] == "MANUAL_REVIEW"]
        cols = [c for c in ["District", "CreditScore", "Income", "LoanAmount", "decision", "reasons",
                            "as_of_date"] if c in queue.columns]
        shown = queue[cols].head(1000)
        st.dataframe(shown.style.map(lambda _: "background-color: #FDEBD0; color: #222", subset=["decision"]),
                     width="stretch", height=450)
        st.caption(f"Showing {len(shown):,} of {len(queue):,}; the export contains all rows.")
        csv_button("⬇️ Download review queue", queue[cols], "acdc_manual_review.csv")

with tab_district:
    include_partial = st.toggle("Include partial season 2024/25-A", value=False)
    try:
        table = district_table(load_context(), include_partial)
    except Exception as e:
        st.error(f"Context tables unavailable ({type(e).__name__}). Check the network or ACDC_DATA_URL.")
    else:
        st.dataframe(table, width="stretch", height=500, hide_index=True)
        st.caption("Slope is a district-level DEM area proxy, not a parcel measurement.")
        csv_button("⬇️ Download district table", table, "acdc_district_context.csv")

with tab_drift:
    baseline_path = ROOT / "loan_risk_prediction_dataset.csv"
    ref = st.file_uploader("Baseline CSV (defaults to the legacy training data)", type=["csv"], key="baseline")
    if portfolio is None:
        st.info("Upload a portfolio to compare against the baseline.")
    elif ref is None and not baseline_path.exists():
        st.info("Upload a baseline CSV.")
    else:
        baseline = pd.read_csv(ref if ref is not None else baseline_path, encoding="utf-8")
        report = detect_drift(baseline, portfolio, NUMERIC)
        if not report["features"]:
            st.info("No shared numeric columns to compare.")
        else:
            d1, d2, d3 = st.columns(3)
            d1.metric("Average PSI", f"{report['avg_psi']:.3f}")
            d2.metric("KS significant", f"{report['pct_ks_significant']:.0f}%")
            d3.metric("Drift detected", "YES" if report["drift_detected"] else "NO")
            st.dataframe(pd.DataFrame(report["features"]).T, width="stretch")
