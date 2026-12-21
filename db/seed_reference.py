"""Seed DISTRICT, SEASON and DISTRICT_CLIMATE from the public data-v2 tables (no personal data).

    python db/seed_reference.py --dry-run          # build and validate rows, no database
    DATABASE_URL=... python db/seed_reference.py   # upsert (needs: pip install "psycopg[binary]")
"""
from __future__ import annotations

import argparse
import os
import sys
from calendar import monthrange
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src import config as C
from src.features import CONTEXT_TABLES
from src.ingest import load_processed

REQUIRED_COLUMNS = {
    "admin2": ("pcode", "district", "province", "area_sqkm", "geometry_wkb"),
    "dem_district_slope": ("admin_pcode", "slope_mean_deg", "available_at"),
    "chirps_seasonal": ("admin_level", "admin_pcode", "season_label", "season_rain_mm", "rain_onset",
                        "available_at", "is_partial_season"),
    "s2_district_seasonal": ("district_pcode", "season_label", "peak_ndvi", "mean_ndvi", "available_at",
                             "is_partial_season"),
}
KEYS = {"district": ("district_pcode",), "season": ("season_label",),
        "district_climate": ("district_pcode", "season_label")}


def season_bounds(label: str) -> tuple:
    year, letter = int(label[:4]), label[-1]
    months = C.SEASON_MONTHS[letter]
    start_year = year if letter == "A" else year + 1
    end_year, end_month = year + 1, months[-1]
    return date(start_year, months[0], 1), date(end_year, end_month, monthrange(end_year, end_month)[1])


def _value(v):
    return None if pd.isna(v) else v


def build_rows(tables: dict) -> dict:
    """Validate the source tables and return {db table: [row dict, ...]}. Missing values stay NULL."""
    for name, columns in REQUIRED_COLUMNS.items():
        missing = sorted(set(columns) - set(tables[name].columns))
        if missing:
            raise ValueError(f"{name}: missing columns {missing}")
    admin = tables["admin2"]
    if sorted(admin["district"]) != sorted(C.DISTRICTS):
        raise ValueError(f"admin2: expected the {len(C.DISTRICTS)} canonical districts, got {len(admin)} rows")
    dem = tables["dem_district_slope"].set_index("admin_pcode")
    districts = []
    for r in admin.itertuples():
        slope = _value(dem["slope_mean_deg"].get(r.pcode))
        districts.append({
            "district_pcode": r.pcode, "district_name": r.district, "province": r.province,
            "area_sqkm": _value(r.area_sqkm), "geom": r.geometry_wkb,
            "slope_mean_deg": None if slope is None else float(slope),
            "slope_source": C.DEM_SOURCE_MISSING if slope is None else C.DEM_SOURCE_AREA_PROXY,
            "available_at": pd.Timestamp(C.DEM_AVAILABLE_AT)})

    rain = tables["chirps_seasonal"]
    rain = rain[rain["admin_level"] == "district"].rename(columns={"admin_pcode": "district_pcode"})
    merged = rain.merge(tables["s2_district_seasonal"], on=["district_pcode", "season_label"], how="outer",
                        suffixes=("_rain", "_s2"))
    if merged.empty or merged.duplicated(["district_pcode", "season_label"]).any():
        raise ValueError("district_climate: empty or duplicate (district, season) rows")
    if set(merged["district_pcode"]) - set(admin["pcode"]):
        raise ValueError("district_climate: unknown district pcode")
    climate = []
    for r in merged.to_dict("records"):
        onset = _value(r["rain_onset"])
        climate.append({
            "district_pcode": r["district_pcode"], "season_label": r["season_label"],
            "season_rain_mm": _value(r["season_rain_mm"]),
            "rain_onset": None if onset is None else pd.Timestamp(onset).date(),
            "peak_ndvi": _value(r["peak_ndvi"]), "mean_ndvi": _value(r["mean_ndvi"]),
            "is_partial_season": r["season_label"] in C.PARTIAL_SEASONS,
            # the row is complete only once its latest source is available
            "available_at": max(pd.Timestamp(v) for v in (r["available_at_rain"], r["available_at_s2"])
                                if pd.notna(v))})
    seasons = []
    for label in sorted(set(merged["season_label"])):
        start, end = season_bounds(label)
        seasons.append({"season_label": label, "season_letter": label[-1], "agri_year": int(label[:4]),
                        "start_date": start, "end_date": end, "is_partial_season": label in C.PARTIAL_SEASONS})
    return {"district": districts, "season": seasons, "district_climate": climate}


def upsert_sql(table: str, columns: list) -> str:
    """Table and column names come from this module only, never from input data."""
    holders = ["ST_Multi(ST_GeomFromWKB(%s, 4326))" if c == "geom" else "%s" for c in columns]
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c not in KEYS[table])
    return (f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join(holders)}) "
            f"ON CONFLICT ({', '.join(KEYS[table])}) DO UPDATE SET {updates}")


def seed(rows: dict, database_url: str) -> None:
    import psycopg

    with psycopg.connect(database_url) as conn, conn.cursor() as cur:
        for table in KEYS:  # parents first
            columns = list(rows[table][0])
            cur.executemany(upsert_sql(table, columns), [[r[c] for c in columns] for r in rows[table]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="validate only; no database")
    args = ap.parse_args(argv)
    url = os.environ.get("DATABASE_URL")
    if not args.dry_run and not url:
        print("DATABASE_URL is not set (use --dry-run to validate without a database)")
        return 1
    try:
        rows = build_rows({n: load_processed(n, cache=True) for n in CONTEXT_TABLES})
    except (ValueError, RuntimeError, OSError) as e:
        print(f"seed FAILED: {e}")
        return 1
    print("rows:", ", ".join(f"{t}={len(r)}" for t, r in rows.items()))
    if args.dry_run:
        print("dry-run OK (nothing written)")
        return 0
    seed(rows, url)
    print("seeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
