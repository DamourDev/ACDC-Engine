"""Open-data ingestion + zero-setup streaming of the published snapshot (Stage 1).

Usage (venv\\Scripts\\python.exe -m src.ingest ...):
  (no flags)                    stream every published file from the GitHub release over HTTPS into memory
                                (smoke check; nothing needs to exist under data/processed/)
  --cache-dir DIR               same, but keep the downloaded files in DIR
  --rebuild [--only a,b]        fetch fresh from upstream public sources and write data/processed/
                                stages: sas, admin (alias hdx), chirps, s2, dem
  --rebuild --full-chirps       also re-stream the daily CHIRPS COGs (default: reuse published daily parquet)

Library use:  from src.ingest import load_processed;  df = load_processed("admin2")

Privacy (Rwanda Law 058/2021): only public Rwanda/District/Sector bounding boxes and geometries are sent
to external services; no loan/parcel data is read or transmitted here.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from . import config as C

HEADERS = {"User-Agent": "acdc-engine-ingest/0.1"}
QUALITY: dict = {}


class IngestError(RuntimeError):
    """Network / HTTP / parse failure while ingesting a source."""


# ------------------------------------------------------------------ helpers
def _request(method, url, retries=3, timeout=120, **kw):
    last = None
    for _ in range(retries):
        try:
            r = requests.request(method, url, headers=HEADERS, timeout=timeout, **kw)
            if r.status_code >= 500:
                last = IngestError(f"HTTP {r.status_code} from {url}")
                continue
            if r.status_code >= 400:
                raise IngestError(f"HTTP {r.status_code} from {url}: {r.text[:200]}")
            return r
        except (requests.ConnectionError, requests.Timeout) as e:
            last = e
    raise IngestError(f"{method} {url} failed after {retries} tries: {last}")


def _json(r, url):
    try:
        return r.json()
    except ValueError as e:
        raise IngestError(f"non-JSON response from {url}: {e}") from e


# ------------------------------------------------------------------ published-data streaming
def processed_filename(name: str) -> str:
    """Logical name ('admin2') or file name ('admin2.parquet') -> published file name."""
    if "." in name:
        return name
    return C.PROCESSED_EXTRA_FILES.get(name, f"{name}.parquet")


def release_url(name: str, base_url: str | None = None) -> str:
    return f"{(base_url or C.RELEASE_BASE_URL).rstrip('/')}/{processed_filename(name)}"


def _parse_bytes(content: bytes, fname: str, url: str):
    try:
        if fname.endswith(".parquet"):
            return pd.read_parquet(io.BytesIO(content))
        if fname.endswith(".json"):
            return json.loads(content.decode("utf-8"))
        if fname.endswith(".csv"):
            return pd.read_csv(io.BytesIO(content), encoding="utf-8")
    except Exception as e:  # pyarrow.ArrowInvalid, JSONDecodeError, UnicodeDecodeError, ParserError ...
        raise IngestError(f"cannot parse {fname} from {url}: {type(e).__name__}: {e}") from e
    raise IngestError(f"unsupported file type: {fname}")


def load_processed(name: str, cache: bool = False, cache_dir=None, base_url: str | None = None,
                   timeout: int = 120, local_first: bool = False):
    """Load one published table straight from the release over HTTPS (no local data/processed/ needed).

    Parquet/CSV -> DataFrame, JSON -> dict.  cache=True keeps the download under `cache_dir`
    (default data/cache/release/<tag>) and re-uses it.  local_first=True prefers data/processed/ (rebuild use).
    Raises IngestError on HTTP / timeout / parse failure."""
    fname = processed_filename(name)
    if local_first and (C.PROCESSED_DIR / fname).exists():
        return _parse_bytes((C.PROCESSED_DIR / fname).read_bytes(), fname, str(C.PROCESSED_DIR / fname))
    url = release_url(name, base_url)
    cpath = None
    if cache:
        import pathlib
        cdir = pathlib.Path(cache_dir) if cache_dir else C.CACHE_DIR / "release" / C.DATA_RELEASE_TAG
        cpath = cdir / fname
        if cpath.exists():
            try:
                return _parse_bytes(cpath.read_bytes(), fname, str(cpath))
            except IngestError:
                cpath.unlink(missing_ok=True)  # corrupt cache -> refetch
    r = _request("GET", url, timeout=timeout)
    obj = _parse_bytes(r.content, fname, url)  # parse before caching so a bad body is never stored
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_bytes(r.content)
    return obj


def _ensure_local(name: str):
    """Make sure data/processed/<name> exists (download from the release if missing)."""
    fname = processed_filename(name)
    p = C.PROCESSED_DIR / fname
    if not p.exists():
        r = _request("GET", release_url(name), timeout=120)
        _parse_bytes(r.content, fname, release_url(name))
        C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.content)
        print(f"[reuse] fetched {fname} from release {C.DATA_RELEASE_TAG}")
    return p


def season_of(ts: pd.Series) -> pd.DataFrame:
    """Vectorised canonical season assignment -> season_letter, season_label, agri_year."""
    m = ts.dt.month
    letter = np.select([m.isin(C.SEASON_MONTHS["A"]), m.isin(C.SEASON_MONTHS["B"]), m.isin(C.SEASON_MONTHS["C"])],
                       ["A", "B", "C"], default="?")
    ay = np.where(m >= 9, ts.dt.year, ts.dt.year - 1)  # agricultural-year start
    label = [f"{y}/{str(y + 1)[2:]}-{l}" for y, l in zip(ay, letter)]
    return pd.DataFrame({"season_letter": letter, "season_label": label, "agri_year": ay}, index=ts.index)


def log_quality(name: str, df: pd.DataFrame, date_col: str | None = None, parse_errors: dict | None = None):
    num = df.select_dtypes("number")
    scalar = df.drop(columns=[c for c in df.columns if df[c].map(lambda v: isinstance(v, (list, dict, np.ndarray))).any()], errors="ignore")
    q = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "duplicates": int(scalar.duplicated().sum()),
        "nulls": {c: int(n) for c, n in df.isna().sum().items() if n},
        "true_zeros": {c: int((num[c] == 0).sum()) for c in num.columns if (num[c] == 0).any()},
        "parse_errors": parse_errors or {},
    }
    if date_col and date_col in df:
        d = pd.to_datetime(df[date_col], errors="coerce")
        q["date_range"] = [str(d.min())[:10], str(d.max())[:10]]
    QUALITY[name] = q
    print(f"[quality] {name}: rows={q['rows']} dupes={q['duplicates']} nulls={sum(q['nulls'].values())} "
          f"parse_err={sum((parse_errors or {}).values())} range={q.get('date_range')}")


def _save(df: pd.DataFrame, name: str, processed=True):
    path = (C.PROCESSED_DIR if processed else C.CACHE_DIR) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def _exists(*names, processed=True):
    base = C.PROCESSED_DIR if processed else C.CACHE_DIR
    return all((base / n).exists() for n in names)


def _write_quality():
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    p = C.PROCESSED_DIR / "quality_report.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(QUALITY)
    p.write_text(json.dumps(old, indent=1, default=str), encoding="utf-8")


# ------------------------------------------------------------------ (a) SAS 2024
def discover_sas_uuids() -> pd.DataFrame:
    """Discover sas_2024 datasets from the public catalogue API (never guessed)."""
    items, page = [], 1
    while True:
        r = _request("GET", C.DATA_GOV_RW_API, params={"limit": 100, "page": page})
        pl = _json(r, C.DATA_GOV_RW_API).get("payload") or {}
        items += pl.get("items", [])
        if page >= int(pl.get("totalPages", 1)):
            break
        page += 1
    rows = [{"uuid": i["id"], "table": i["tableName"], "display_name": i["displayName"]}
            for i in items if i.get("schemaName") == C.SAS_2024_SCHEMA]
    df = pd.DataFrame(rows).sort_values("table").reset_index(drop=True)
    df["confirmed_in_brief"] = df.uuid.isin(C.SAS_2024_CONFIRMED_UUIDS)
    return df


def _coerce_numeric(s: pd.Series):
    """to_numeric without silent zero-fill; returns (series, n_unparseable)."""
    nn = s.notna() & (s.astype(str).str.strip() != "")
    conv = pd.to_numeric(s, errors="coerce")
    return conv, int((nn & conv.isna()).sum())


def ingest_sas(refresh=False):
    attr = {k: os.environ.get(k) for k in C.DATA_GOV_RW_DOWNLOAD_ENV}
    if not all(attr.values()):
        print("[sas] SKIPPED_NO_CONTACT_VARS (DATAGOVRW_* not all set); existing sas_2024_resolution.csv preserved")
        QUALITY["_sas_status"] = "SKIPPED_NO_CONTACT_VARS"
        _ensure_local("sas_2024_resolution")
        return
    res = discover_sas_uuids()
    res["download_status"] = "pending"
    have_attr = True
    for i, row in res.iterrows():
        out = f"sas_2024_{row.table}.parquet"
        if _exists(out, processed=False) and not refresh:
            res.loc[i, "download_status"] = "cached"
            continue
        if not have_attr:
            res.loc[i, "download_status"] = "BLOCKED: attribution env vars not set"
            continue
        url = f"{C.DATA_GOV_RW_API}/{row.uuid}/download"
        body = {"name": attr["DATAGOVRW_NAME"], "email": attr["DATAGOVRW_EMAIL"], "phone": attr["DATAGOVRW_PHONE"],
                "usageType": attr["DATAGOVRW_USAGE_TYPE"], "purposes": [attr["DATAGOVRW_PURPOSES"]]}
        try:
            r = _request("POST", url, params={"format": "csv"}, json=body, timeout=300)
            raw = pd.read_csv(io.BytesIO(r.content), dtype=str, encoding="utf-8")
        except (IngestError, pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as e:
            res.loc[i, "download_status"] = f"FAILED: {type(e).__name__}"
            continue
        perr, df = {}, pd.DataFrame(index=raw.index)
        for c in raw.columns:
            conv, bad = _coerce_numeric(raw[c])
            if raw[c].notna().sum() > 0 and conv.notna().sum() >= 0.95 * raw[c].notna().sum():
                df[c] = conv
                if bad:
                    perr[c] = bad
            else:
                df[c] = raw[c]
        df["season_label"] = f"2023/24-{re.search(r'season([ABC])', row.table, re.I).group(1).upper()}"
        _save(df, out, processed=False)
        log_quality(f"sas:{row.table}", df, parse_errors=perr)
        res.loc[i, "download_status"] = "ok"
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(C.PROCESSED_DIR / "sas_2024_resolution.csv", index=False, encoding="utf-8")
    print(res[["uuid", "table", "confirmed_in_brief", "download_status"]].to_string())
    QUALITY["_sas_status"] = f"DOWNLOADED {int(res.download_status.isin(['ok', 'cached']).sum())}/{len(res)}"


# ------------------------------------------------------------------ (b) HDX boundaries
def _std_name(s):
    return None if s is None or (isinstance(s, float) and np.isnan(s)) else re.sub(r"\s+", " ", str(s)).strip().title()


def ingest_hdx(refresh=False):
    names = [f"admin{i}.parquet" for i in range(4)]
    if _exists(*names) and not refresh:
        print("[hdx] cached")
        return
    import shapely
    from shapely.geometry import shape
    pkg = _json(_request("GET", C.HDX_PACKAGE_URL), C.HDX_PACKAGE_URL)["result"]
    cands = [r for r in pkg["resources"] if r["format"].lower() == "geojson"]
    if not cands:
        raise IngestError("no GeoJSON resource in cod-ab-rwa package")
    url = max(cands, key=lambda r: r.get("last_modified") or "")["url"]
    r = _request("GET", url, timeout=300)
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile as e:
        raise IngestError(f"bad zip from {url}") from e
    for lvl in range(4):
        member = next(n for n in z.namelist() if n.endswith(f"admin{lvl}.geojson"))
        rows = []
        for f in json.loads(z.read(member))["features"]:
            p = f["properties"]
            g = shape(f["geometry"])
            if lvl >= 2:
                g = g.simplify(0.0005, preserve_topology=True)
            rows.append({
                "pcode": p[f"adm{lvl}_pcode"], "name": _std_name(p[f"adm{lvl}_name"]),
                "district_pcode": p.get("adm2_pcode"), "district": _std_name(p.get("adm2_name")),
                "province": _std_name(p.get("adm1_name")), "area_sqkm": p.get("area_sqkm"),
                "geometry_wkb": shapely.to_wkb(g), "hdx_updated": p.get("updated"), "level": lvl,
            })
        df = pd.DataFrame(rows)
        if lvl == 2:
            bad = set(df.name) ^ set(C.DISTRICTS)
            if bad:
                print(f"[hdx] WARNING district names differing from config enum: {sorted(bad)}")
        _save(df, f"admin{lvl}.parquet")
        log_quality(f"hdx:admin{lvl}", df.drop(columns="geometry_wkb"))


def load_admin(level: int):
    import shapely
    df = load_processed(f"admin{level}", local_first=True)  # local if built, else streamed from the release
    df["geometry"] = shapely.from_wkb(df.geometry_wkb)
    return df


# ------------------------------------------------------------------ (c) CHIRPS
def _rain_onset(dates: np.ndarray, mm: np.ndarray):
    """rain_onset (DEFINITION): first day d in the season such that sum(mm[d:d+3]) >= 20 mm AND
    there is no run of 7 consecutive dry days (<1 mm) starting within the following 21 days.
    NaT if none found or the series has gaps/insufficient length."""
    n = len(mm)
    if n < 24 or np.isnan(mm).any():
        return pd.NaT
    c3 = np.convolve(mm, np.ones(3), "valid")
    dry = (mm < 1.0).astype(float)
    run7 = np.convolve(dry, np.ones(7), "valid") == 7  # run7[k]: days k..k+6 all dry
    for d in range(0, n - 23):
        if c3[d] >= 20.0 and not run7[d + 3: d + 3 + 15].any():
            return pd.Timestamp(dates[d])
    return pd.NaT


def _chirps_window():
    x0, y0, x1, y1 = C.RWANDA_BBOX
    return (int(np.floor((60 - y1) / 0.05)), int(np.ceil((60 - y0) / 0.05)),
            int(np.floor((x0 + 180) / 0.05)), int(np.ceil((x1 + 180) / 0.05)))


def _read_chirps_day(href, win):
    import rasterio
    from rasterio.windows import Window
    r0, r1, c0, c1 = win
    last = None
    for _ in range(3):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                              GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1"):
                with rasterio.open(href) as ds:
                    a = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype("float32")
            a[a == C.CHIRPS_NODATA] = np.nan
            a[a < 0] = np.nan
            return a
        except Exception as e:  # rasterio.errors.RasterioIOError / GDAL errors
            last = e
    print(f"[chirps] read failed ...{href[-24:]}: {type(last).__name__}")
    return None


def _fetch_chirps(index: pd.DataFrame, start, end, win, workers=24):
    sel = index[(index.d >= pd.Timestamp(start)) & (index.d <= pd.Timestamp(end))].sort_values("d")
    with ThreadPoolExecutor(workers) as ex:
        arrs = list(ex.map(lambda h: _read_chirps_day(h, win), sel.href))
    return sel.d.reset_index(drop=True), arrs


def _chirps_index():
    r = _request("GET", C.CHIRPS_INDEX_URL, timeout=180)
    idx = pd.read_parquet(io.BytesIO(r.content), columns=["id", "datetime", "assets"])
    idx["href"] = idx.assets.map(lambda a: a["band"]["href"])
    idx["d"] = pd.to_datetime(idx.datetime).dt.tz_localize(None).dt.normalize()
    return idx.drop_duplicates("d")[["d", "href"]]


def _prelim_listing_exists() -> bool:
    for suffix in ("collection.geoparquet", "collection.json"):
        try:
            _request("GET", C.CHIRPS_PRELIM_PREFIX + suffix, retries=1, timeout=30)
            return True
        except IngestError:
            continue
    return False


def _pixel_admin_maps(win):
    """Pixel -> admin mapping (pixel centre within polygon). Sectors with no pixel centre
    fall back to the nearest pixel to a representative point (documented)."""
    import shapely
    r0, r1, c0, c1 = win
    rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    lon = (-180 + 0.05 * (cc + 0.5)).ravel()
    lat = (60 - 0.05 * (rr + 0.5)).ravel()
    pts = shapely.points(lon, lat)
    out = {}
    for lvl in (2, 3):
        adm = load_admin(lvl)
        pi, gi = shapely.STRtree(adm.geometry.values).query(pts, predicate="within")
        m = pd.DataFrame({"pix": pi, "pcode": adm.pcode.values[gi]}).drop_duplicates("pix")
        if lvl == 3:
            miss = adm[~adm.pcode.isin(m.pcode)]
            extra = []
            for _, s in miss.iterrows():
                cen = s.geometry.representative_point()
                extra.append({"pix": int(np.argmin((lon - cen.x) ** 2 + (lat - cen.y) ** 2)), "pcode": s.pcode})
            out["sector_fallback_n"] = len(extra)
            if extra:
                m = pd.concat([m, pd.DataFrame(extra)], ignore_index=True)
        out[lvl] = m
    return out


def _agg_grid(days: pd.Series, arrs, mapping: pd.DataFrame, level_name: str):
    ok = [i for i, a in enumerate(arrs) if a is not None]
    stack = np.stack([arrs[i].ravel() for i in ok]).astype("float32")  # days x pixels
    dd = days.iloc[ok].values
    out = []
    for pcode, g in mapping.groupby("pcode"):
        sub = stack[:, g.pix.values]
        with np.errstate(all="ignore"):
            mean = np.nanmean(sub, axis=1)  # NaN stays NaN if all pixels missing (never 0)
        out.append(pd.DataFrame({"admin_pcode": pcode, "date": dd, "rain_mm": mean, "n_pixels": sub.shape[1]}))
    df = pd.concat(out, ignore_index=True)
    df["admin_level"] = level_name
    return df


def _tag_seasons(df):
    df["available_at"] = df["date"] + pd.Timedelta(days=1)  # configured assumption; CHIRPS latency not verified
    s = season_of(df["date"])
    df["season_letter"], df["season_label"], df["agri_year"] = s.season_letter.values, s.season_label.values, s.agri_year.values
    return df


def _build_chirps_seasonal(dist: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    s0 = C.SAS_2024_WINDOW[0]
    rows = []
    sas = pd.concat([dist[dist.date >= pd.Timestamp(s0)], sec])
    for (lvl, pc, sl), g in sas.groupby(["admin_level", "admin_pcode", "season_label"]):
        g = g.sort_values("date")
        rows.append({"admin_level": lvl, "admin_pcode": pc, "season_label": sl, "season_letter": g.season_letter.iat[0],
                     "season_rain_mm": float(g.rain_mm.sum(skipna=True)), "n_days": len(g),
                     "n_missing_days": int(g.rain_mm.isna().sum()),
                     "rain_onset": _rain_onset(g.date.values, g.rain_mm.values),
                     "available_at": g.available_at.max()})
    seas = pd.DataFrame(rows)
    seas["is_partial_season"] = seas.season_label.isin(C.PARTIAL_SEASONS)
    seas["rain_onset_definition"] = "first day with 3-day sum>=20mm and no 7-day dry(<1mm) run in the following 21 days"
    return seas


def _onset_missing_report(dist: pd.DataFrame, seas: pd.DataFrame):
    """rain_onset missing rate per season_label (historical baseline seasons from district daily; SAS seasons
    also at sector level). Missing = no onset found OR series too short/gappy."""
    rep = {}
    for sl, g in dist.groupby("season_label"):
        on = [_rain_onset(x.sort_values("date").date.values, x.sort_values("date").rain_mm.values)
              for _, x in g.groupby("admin_pcode")]
        miss = int(sum(pd.isna(v) for v in on))
        rep[sl] = {"admin2": {"n": len(on), "missing": miss, "missing_pct": round(100 * miss / len(on), 1)},
                   "is_partial_season": bool(sl in C.PARTIAL_SEASONS), "n_days_max": int(g.groupby("admin_pcode").size().max())}
    for (lvl, sl), g in seas[seas.admin_level == "sector"].groupby(["admin_level", "season_label"]):
        miss = int(g.rain_onset.isna().sum())
        rep.setdefault(sl, {})["admin3"] = {"n": len(g), "missing": miss, "missing_pct": round(100 * miss / len(g), 1)}
    QUALITY["_rain_onset_missing_by_season"] = dict(sorted(rep.items()))
    print("[chirps] rain_onset missing % (admin2):", {k: v["admin2"]["missing_pct"] for k, v in sorted(rep.items())})


def _daily_available(name):
    return (C.PROCESSED_DIR / f"{name}.parquet").exists()


def ingest_chirps(refresh=False, full=False):
    outs = ["chirps_district_daily.parquet", "chirps_sector_daily_sas.parquet", "chirps_seasonal.parquet",
            "chirps_baseline_district_season.parquet", "chirps_vs_legacy_monthly.parquet"]
    if _exists(*outs) and not refresh:
        print("[chirps] cached")
        return
    if not full:  # reuse already-published daily series: no COG re-streaming, only seasonal metadata is rebuilt
        dist = load_processed("chirps_district_daily", local_first=True)
        sec = load_processed("chirps_sector_daily_sas", local_first=True)
        seas = _build_chirps_seasonal(dist, sec)
        _save(seas, "chirps_seasonal.parquet")
        log_quality("chirps:seasonal", seas, "available_at")
        for n in ("chirps_district_daily", "chirps_sector_daily_sas", "chirps_baseline_district_season",
                  "chirps_vs_legacy_monthly", "chirps_vs_legacy_summary"):
            _ensure_local(n)
        _onset_missing_report(dist, seas)
        return
    win = _chirps_window()
    idx = _chirps_index()
    print(f"[chirps] index days={len(idx)} {idx.d.min().date()}..{idx.d.max().date()} "
          f"prelim_index_exists={_prelim_listing_exists()} (prelim not used)")
    maps = _pixel_admin_maps(win)
    print(f"[chirps] sectors without a pixel centre (nearest-pixel fallback): {maps['sector_fallback_n']}")

    s0, s1 = C.SAS_2024_WINDOW
    b0, b1 = C.CHIRPS_BASELINE_WINDOW
    days, arrs = _fetch_chirps(idx, b0, s1, win)
    nfail = sum(a is None for a in arrs)
    dist = _tag_seasons(_agg_grid(days, arrs, maps[2], "district"))
    sas_mask = (days >= pd.Timestamp(s0)).values
    sec = _tag_seasons(_agg_grid(days[sas_mask].reset_index(drop=True),
                                 [a for a, m in zip(arrs, sas_mask) if m], maps[3], "sector"))
    miss_days = len(set(pd.date_range(b0, s1)) - set(days))
    _save(dist, "chirps_district_daily.parquet")
    _save(sec, "chirps_sector_daily_sas.parquet")
    log_quality("chirps:district_daily", dist, "date", {"failed_day_reads": nfail, "calendar_days_missing_from_index": miss_days})
    log_quality("chirps:sector_daily_sas", sec, "date")

    seas = _build_chirps_seasonal(dist, sec)
    _save(seas, "chirps_seasonal.parquet")
    log_quality("chirps:seasonal", seas, "available_at")
    _onset_missing_report(dist, seas)

    b = dist[dist.date <= pd.Timestamp(b1)].groupby(["admin_pcode", "season_letter", "agri_year"]).agg(
        tot=("rain_mm", "sum"), n=("rain_mm", "size")).reset_index()
    bl = b.groupby(["admin_pcode", "season_letter"]).agg(long_run_mean_mm=("tot", "mean"), long_run_std_mm=("tot", "std"),
                                                         n_seasons=("tot", "size")).reset_index()
    bl["baseline_window"] = f"{b0}..{b1}"
    _save(bl, "chirps_baseline_district_season.parquet")
    log_quality("chirps:baseline", bl)

    # ---- cross-check vs legacy CSV (2000-2014)
    cc0, cc1 = C.CHIRPS_CROSSCHECK_WINDOW
    d2, a2 = _fetch_chirps(idx, cc0, cc1, win)
    nf2 = sum(a is None for a in a2)
    dd = _agg_grid(d2, a2, maps[2], "district")
    dd["month"] = dd["date"].dt.to_period("M").dt.to_timestamp()
    mon = dd.groupby(["admin_pcode", "month"]).agg(chirps_mm=("rain_mm", "sum"), n_days=("rain_mm", "count")).reset_index()
    mon.loc[mon.n_days < mon.month.dt.days_in_month, "chirps_mm"] = np.nan  # incomplete month -> missing
    mon = mon.merge(load_admin(2)[["pcode", "name"]].rename(columns={"pcode": "admin_pcode", "name": "district"}), on="admin_pcode")
    wide = pd.read_csv(C.LEGACY_RAINFALL_CSV, encoding="utf-8")
    leg = wide.melt("District", var_name="m", value_name="legacy_mm")
    leg["month"] = pd.to_datetime(leg.m, format="%b-%y")
    leg["district"] = leg.District.map(_std_name)
    mon = mon.merge(leg[["district", "month", "legacy_mm", "m"]], on=["district", "month"], how="left")
    mon["legacy_floor_11_8"] = mon.legacy_mm.round(1).eq(11.8)
    w = wide.set_index("District")
    cols = list(w.columns)
    dup_pairs = [(a, b2) for i, a in enumerate(cols) for b2 in cols[i + 1:] if w[a].equals(w[b2])]
    mon["legacy_dup_pair"] = mon.m.isin({x for p in dup_pairs for x in p})
    _save(mon, "chirps_vs_legacy_monthly.parquet")
    log_quality("chirps:crosscheck_monthly", mon, "month", {"failed_day_reads": nf2})
    clean = mon.dropna(subset=["chirps_mm", "legacy_mm"])
    summ = {}
    for tag, d in (("all", clean), ("excl_artifacts", clean[~clean.legacy_floor_11_8 & ~clean.legacy_dup_pair])):
        summ[tag] = {"n": int(len(d)), "corr": round(float(d.chirps_mm.corr(d.legacy_mm)), 3),
                     "mae_mm": round(float((d.chirps_mm - d.legacy_mm).abs().mean()), 2)}
    summ["overlap_months"] = int(mon.month.nunique())
    summ["floor_11_8_cells"] = int(mon.legacy_floor_11_8.sum())
    summ["floor_11_8_months"] = int(mon[mon.legacy_floor_11_8].month.nunique())
    summ["dup_pairs_found"] = dup_pairs
    (C.PROCESSED_DIR / "chirps_vs_legacy_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("[chirps] vs legacy:", json.dumps(summ))


# ------------------------------------------------------------------ (d) Sentinel-2
S2_MIN_CLEAR_FRAC = 0.3  # configured: sector-scene is a clear observation if >=30% valid pixels
S2_DECIMATION = 8  # COG overviews read at ~80 m (documented speed trade-off)


def _stac_search(start, end):
    body = {"collections": [C.S2_COLLECTION], "bbox": list(C.RWANDA_BBOX),
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 200}
    url, items = C.STAC_URL + "/search", []
    while True:
        j = _json(_request("POST", url, json=body), url)
        items += j.get("features", [])
        nxt = [l for l in j.get("links", []) if l.get("rel") == "next"]
        if not nxt:
            return items
        body = {**body, **nxt[0].get("body", {})}


def _month_ranges(a, b):
    cur = pd.Timestamp(a).replace(day=1)
    while cur <= pd.Timestamp(b):
        nxt = cur + pd.offsets.MonthBegin(1)
        yield cur.date().isoformat(), min(nxt - pd.Timedelta(days=1), pd.Timestamp(b)).date().isoformat()
        cur = nxt


_tile_cache: dict = {}


def _tile_geom(href_red, sector_polys, tries=4, tile=None):
    """tile = MGRS grid code; geometry is identical for every scene of a tile, so cache before any network I/O."""
    if tile is not None and tile in _tile_cache:
        return _tile_cache[tile]
    for k in range(tries):
        try:
            res = _tile_geom_once(href_red, sector_polys)
            if tile is not None:
                _tile_cache[tile] = res
            return res
        except OSError:  # RasterioIOError (DNS/HTTP hiccups)
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


def _tile_geom_once(href_red, sector_polys):
    """Per-tile decimated window + sector-id raster (public polygons only; cached)."""
    import rasterio
    with rasterio.Env(GDAL_HTTP_TIMEOUT="45", GDAL_HTTP_CONNECTTIMEOUT="15", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        return _tile_geom_core(href_red, sector_polys)


def _tile_geom_core(href_red, sector_polys):
    import rasterio
    from affine import Affine
    from rasterio import features
    from rasterio.warp import transform_bounds, transform_geom
    from rasterio.windows import Window, from_bounds
    with rasterio.open(href_red) as ds:
        key = str(ds.crs) + str(tuple(ds.transform))
        if key in _tile_cache:
            return _tile_cache[key]
        b = transform_bounds("EPSG:4326", ds.crs, *C.RWANDA_BBOX)
        w = from_bounds(*b, transform=ds.transform)
        F = S2_DECIMATION
        c0, r0 = max(0, int(w.col_off) // F * F), max(0, int(w.row_off) // F * F)
        c1 = min(ds.width // F * F, int(np.ceil((w.col_off + w.width) / F)) * F)
        r1 = min(ds.height // F * F, int(np.ceil((w.row_off + w.height) / F)) * F)
        if c1 - c0 < F or r1 - r0 < F:
            _tile_cache[key] = None
            return None
        win = Window(c0, r0, c1 - c0, r1 - r0)
        shape = (int(win.height) // F, int(win.width) // F)
        tr = ds.window_transform(win) * Affine.scale(F)
        shapes = [(transform_geom("EPSG:4326", ds.crs, g), i + 1) for i, g in enumerate(sector_polys)]
        ids = features.rasterize(shapes, out_shape=shape, transform=tr, fill=0, dtype="int32")
        _tile_cache[key] = (win, shape, ids) if ids.any() else None
        return _tile_cache[key]


def _scene_stats(item, sector_polys, n_sec):
    import rasterio
    from rasterio.enums import Resampling
    a = item["assets"]
    miss = [k for k in ("red", "nir", "scl") if k not in a]
    if miss:
        return None, f"missing assets {miss}"
    try:
        g = _tile_geom(a["red"]["href"], sector_polys, tile=item["properties"].get("grid:code"))
    except OSError as e:
        return None, f"tile geometry {type(e).__name__}"
    if g is None:
        return None, "no overlap"
    win, shape, ids = g
    dt = pd.Timestamp(item["properties"]["datetime"]).tz_localize(None)
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                          GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1", GDAL_HTTP_TIMEOUT="45", GDAL_HTTP_CONNECTTIMEOUT="15"):
            def rd(k):
                for t in range(3):
                    try:
                        with rasterio.open(a[k]["href"]) as ds:
                            return ds.read(1, window=win, out_shape=shape, resampling=Resampling.nearest)
                    except OSError:
                        if t == 2:
                            raise
                        time.sleep(2 * (t + 1))
            red, nir, scl = rd("red"), rd("nir"), rd("scl")
    except Exception as e:
        return None, f"read error {type(e).__name__}"
    nodata = (red == C.S2_NODATA) | (nir == C.S2_NODATA)
    off = C.S2_OFFSET if dt >= pd.Timestamp(C.S2_BASELINE_CUTOVER) else 0.0
    r = red.astype("float32") * C.S2_SCALE + off
    n = nir.astype("float32") * C.S2_SCALE + off
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (n - r) / (n + r)
    valid = np.isin(scl, C.SCL_VALID_CLASSES) & ~nodata & np.isfinite(ndvi) & (ndvi >= -1) & (ndvi <= 1)
    inside = ids > 0
    tot = np.bincount(ids[inside], minlength=n_sec + 1)
    vm = valid & inside
    nv = np.bincount(ids[vm], minlength=n_sec + 1)
    sm = np.bincount(ids[vm], weights=ndvi[vm], minlength=n_sec + 1)
    idx = np.nonzero(tot)[0]
    idx = idx[idx > 0]
    return pd.DataFrame({"sector_idx": idx - 1, "date": dt.normalize(), "item_id": item["id"],
                         "ndvi_sum": sm[idx], "n_valid": nv[idx], "n_total": tot[idx]}), "ok"


def _scene_stats_retry(item, polys, n_sec):
    """_scene_stats with exponential backoff (max C.S2_RETRY_ATTEMPTS, wall-clock guard).
    Returns (df|None, reason, attempts). Only transient read failures are retried."""
    t0 = time.time()
    for att in range(1, C.S2_RETRY_ATTEMPTS + 1):
        df, why = _scene_stats(item, polys, n_sec)
        if df is not None or not why.startswith(("tile geometry", "read error")):
            return df, why, att
        if att == C.S2_RETRY_ATTEMPTS or time.time() - t0 > C.S2_SCENE_TIMEOUT_S:
            return df, why, att
        time.sleep(C.S2_RETRY_BACKOFF_S * 2 ** (att - 1))


def _seasonal_summary(g):
    clear = g[g.is_clear_obs]
    return pd.Series({"peak_ndvi": clear.ndvi_mean.max() if len(clear) else np.nan,
                      "mean_ndvi": clear.ndvi_mean.mean() if len(clear) else np.nan,
                      "n_obs": len(g), "clear_satellite_obs": len(clear), "n_cloud_gap_obs": len(g) - len(clear),
                      "available_at": g.available_at.max()})


def _scene_table(df, keys):
    sd = df.groupby(keys + ["date"], as_index=False)[["ndvi_sum", "n_valid", "n_total"]].sum()
    sd["clear_frac"] = sd.n_valid / sd.n_total
    sd["ndvi_mean"] = sd.ndvi_sum / sd.n_valid.where(sd.n_valid > 0)
    sd["is_clear_obs"] = sd.clear_frac >= S2_MIN_CLEAR_FRAC
    sd["available_at"] = sd.date + pd.Timedelta(days=1)
    s = season_of(sd["date"])
    sd["season_letter"], sd["season_label"], sd["agri_year"] = s.season_letter.values, s.season_label.values, s.agri_year.values
    sd["is_partial_season"] = sd.season_label.isin(C.PARTIAL_SEASONS)
    return sd


def ingest_s2(refresh=False):
    outs = ["s2_sector_scene_ndvi.parquet", "s2_sector_seasonal.parquet", "s2_district_seasonal.parquet"]
    if _exists(*outs) and not refresh:
        print("[s2] cached")
        return
    s0, s1 = C.SAS_2024_WINDOW
    sec = load_admin(3)
    polys = list(sec.geometry.values)
    chosen, nsearch = [], 0
    for a, b in _month_ranges(s0, s1):
        items = _stac_search(a, b)
        nsearch += len(items)
        df = pd.DataFrame([{"i": k, "tile": it["properties"].get("grid:code"),
                            "cc": it["properties"].get("eo:cloud_cover", 100.0)} for k, it in enumerate(items)])
        if df.empty:
            continue
        lab = season_of(pd.Series([pd.Timestamp(a)])).season_label.iat[0]
        cap = C.S2_MAX_SCENES_BY_SEASON.get(lab, C.S2_MAX_SCENES_DEFAULT)  # Season B: 4, others: 2
        chosen += [items[k] for k in df.sort_values("cc").groupby("tile").head(cap).i]
    print(f"[s2] items found={nsearch} scenes selected={len(chosen)}")
    if chosen:
        print("[s2] asset keys (first item):", sorted(chosen[0]["assets"]), "baseline:", chosen[0]["properties"].get("s2:processing_baseline"))
    for it in chosen:  # serial tile-geometry warm-up avoids duplicate rasterization
        if "red" in it["assets"]:
            try:
                _tile_geom(it["assets"]["red"]["href"], polys, tile=it["properties"].get("grid:code"))
            except OSError as e:
                print(f"[s2] tile warm-up failed for {it['id']}: {type(e).__name__}")
    before = None
    if (C.PROCESSED_DIR / "s2_sector_seasonal.parquet").exists():
        b_ = pd.read_parquet(C.PROCESSED_DIR / "s2_sector_seasonal.parquet")
        before = {sl: int((g.clear_satellite_obs == 0).sum()) for sl, g in b_.groupby("season_label")}
    cache_p = C.CACHE_DIR / "s2_scene_stats.parquet"  # per-scene results (resume / incremental)
    cached = pd.read_parquet(cache_p) if cache_p.exists() else pd.DataFrame()
    done = set(cached.item_id) if len(cached) else set()
    todo = [it for it in chosen if it["id"] not in done]
    stats, skipped, retried, recovered = ([cached[cached.item_id.isin({i["id"] for i in chosen})]] if len(cached) else []), {}, 0, 0
    with ThreadPoolExecutor(4) as ex:
        for k, (df, why, att) in enumerate(ex.map(lambda it: _scene_stats_retry(it, polys, len(polys)), todo)):
            if k % 40 == 0:
                print(f"[s2] progress {k}/{len(todo)} (cached {len(done)})", flush=True)
            retried += att > 1
            if df is None:
                skipped[why] = skipped.get(why, 0) + 1
            else:
                recovered += att > 1
                stats.append(df)
    print(f"[s2] scenes processed={sum(x.item_id.nunique() for x in stats)} skipped={skipped} retried={retried} recovered={recovered}")
    if stats:
        C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.concat([x for x in stats], ignore_index=True).to_parquet(cache_p, index=False)
    if not stats:
        raise IngestError(f"no Sentinel-2 scenes processed; skipped={skipped}")
    sc = pd.concat(stats, ignore_index=True)
    sc["admin_pcode"] = sec.pcode.values[sc.sector_idx]
    sc["district_pcode"] = sec.district_pcode.values[sc.sector_idx]
    sd = _scene_table(sc, ["admin_pcode", "district_pcode"])
    _save(sd.drop(columns="ndvi_sum"), "s2_sector_scene_ndvi.parquet")
    log_quality("s2:sector_scene", sd, "date")

    ss = sd.groupby(["admin_pcode", "district_pcode", "season_label"]).apply(_seasonal_summary, include_groups=False).reset_index()
    full = pd.MultiIndex.from_product([sec.pcode, sd.season_label.unique()], names=["admin_pcode", "season_label"]).to_frame(index=False)
    full = full.merge(sec[["pcode", "district_pcode"]].rename(columns={"pcode": "admin_pcode"}), on="admin_pcode")
    ss = full.merge(ss, on=["admin_pcode", "district_pcode", "season_label"], how="left")
    cnt = ["n_obs", "clear_satellite_obs", "n_cloud_gap_obs"]
    ss[cnt] = ss[cnt].fillna(0).astype(int)  # zero scenes = a genuine count of 0, peak_ndvi stays NaN
    ss["is_partial_season"] = ss.season_label.isin(C.PARTIAL_SEASONS)
    _save(ss, "s2_sector_seasonal.parquet")
    log_quality("s2:sector_seasonal", ss, "available_at")
    after = {sl: int((g.clear_satellite_obs == 0).sum()) for sl, g in ss.groupby("season_label")}
    QUALITY["_s2_retry"] = {"scenes_selected": len(chosen), "retried": int(retried), "recovered": int(recovered),
                            "still_failed": int(sum(skipped.values())), "skipped_reasons": skipped,
                            "sectors_no_clear_obs_before": before, "sectors_no_clear_obs_after": after,
                            "caps": {"default": C.S2_MAX_SCENES_DEFAULT, **C.S2_MAX_SCENES_BY_SEASON}}
    gap = ss.groupby("season_label").agg(sectors=("admin_pcode", "size"), sectors_no_clear_obs=("clear_satellite_obs", lambda s: int((s == 0).sum())),
                                         cloud_gap_obs=("n_cloud_gap_obs", "sum"))
    print("[s2] cloud-gap counts per season:\n" + gap.to_string())

    dd = _scene_table(sc, ["district_pcode"])
    ds_ = dd.groupby(["district_pcode", "season_label"]).apply(_seasonal_summary, include_groups=False).reset_index()
    ds_["is_partial_season"] = ds_.season_label.isin(C.PARTIAL_SEASONS)
    _save(ds_, "s2_district_seasonal.parquet")
    log_quality("s2:district_seasonal", ds_, "available_at")


# ------------------------------------------------------------------ (e) Copernicus DEM GLO-30 slope
_WGS84_A, _WGS84_E2 = 6378137.0, 0.00669437999014


def _meters_per_degree(lat_deg):
    """Exact WGS84 metres per degree of (longitude, latitude) at geodetic latitude(s)."""
    phi = np.radians(lat_deg)
    w = 1.0 - _WGS84_E2 * np.sin(phi) ** 2
    return np.radians(1) * _WGS84_A * np.cos(phi) / np.sqrt(w), np.radians(1) * _WGS84_A * (1 - _WGS84_E2) / w ** 1.5


def _dem_tiles(bounds):
    """Tiles intersecting bounds, resolved from the bucket's tileList.txt (never guessed)."""
    r = _request("GET", f"{C.DEM_BUCKET_URL}/tileList.txt", timeout=180)
    pat = re.compile(r"^Copernicus_DSM_COG_10_([NS])(\d{2})_00_([EW])(\d{3})_00_DEM$")
    x0, y0, x1, y1 = bounds
    out = []
    for line in r.text.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        lat = int(m[2]) * (1 if m[1] == "N" else -1)  # SW corner
        lon = int(m[4]) * (1 if m[3] == "E" else -1)
        if lat < y1 and lat + 1 > y0 and lon < x1 and lon + 1 > x0:
            out.append((line.strip(), lat, lon))
    if not out:
        raise IngestError("no Copernicus DEM tiles resolved for the Rwanda bbox")
    return out


def _read_tile(name):
    """Download the whole COG in one GET (far faster than per-block /vsicurl reads) and decode in memory."""
    from rasterio.io import MemoryFile
    url = f"{C.DEM_BUCKET_URL}/{name}/{name}.tif"
    r = _request("GET", url, timeout=300)
    try:
        with MemoryFile(r.content) as mf, mf.open() as ds:
            if ds.shape != (3600, 3600):
                raise IngestError(f"unexpected DEM tile shape {ds.shape} for {name}")
            return ds.read(1, masked=True).astype("float32").filled(np.nan)  # nodata -> NaN
    except OSError as e:  # rasterio.errors.RasterioIOError
        raise IngestError(f"cannot decode DEM tile {name}: {e}") from e


def _horn_slope_deg(z, lat_top, px_deg, chunk=512):
    """Horn 3x3 slope (degrees) with METRIC pixel spacing (per-row metres/degree at the pixel latitude).
    Any NaN in the 3x3 neighbourhood -> NaN. Returns array of shape (H-2, W-2)."""
    H, W = z.shape
    lat = lat_top - (np.arange(H) + 0.5) * px_deg
    mx, my = _meters_per_degree(lat)
    dx, dy = (mx * px_deg).astype("float64"), (my * px_deg).astype("float64")
    out = np.empty((H - 2, W - 2), dtype="float32")
    for r0 in range(1, H - 1, chunk):
        r1 = min(r0 + chunk, H - 1)
        a = z[r0 - 1:r1 + 1].astype("float64")
        z1, z2, z3 = a[:-2, :-2], a[:-2, 1:-1], a[:-2, 2:]
        z4, z6 = a[1:-1, :-2], a[1:-1, 2:]
        z7, z8, z9 = a[2:, :-2], a[2:, 1:-1], a[2:, 2:]
        d = dx[r0:r1, None]
        e = dy[r0:r1, None]
        dzdx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8 * d)
        dzdy = ((z7 + 2 * z8 + z9) - (z1 + 2 * z2 + z3)) / (8 * e)
        out[r0 - 1:r1 - 1] = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    return out


def ingest_dem(refresh=False):
    outs = ["dem_district_slope.parquet", "dem_sector_slope.parquet"]
    if _exists(*outs) and not refresh:
        print("[dem] cached")
        return
    import shapely
    from affine import Affine
    from rasterio import features
    from shapely.geometry import mapping
    b = tuple(float(v) for v in shapely.from_wkb(load_admin(0).geometry_wkb.iat[0]).bounds)
    tiles = _dem_tiles(b)
    print(f"[dem] tiles resolved from tileList.txt: {[t[0][-18:-4] for t in tiles]}")
    px = 1 / 3600
    pad = 0.002
    top = np.ceil((b[3] + pad) / px) * px
    left = np.floor((b[0] - pad) / px) * px
    H = int(round((top - np.floor((b[1] - pad) / px) * px) / px))
    W = int(round((np.ceil((b[2] + pad) / px) * px - left) / px))
    Z = np.full((H, W), np.nan, dtype="float32")
    with ThreadPoolExecutor(3) as ex:
        arrs = list(ex.map(lambda t: _read_tile(t[0]), tiles))
    for (name, lat, lon), t in zip(tiles, arrs):
        r_off, c_off = int(round((top - (lat + 1)) / px)), int(round((lon - left) / px))
        r0, c0 = max(r_off, 0), max(c_off, 0)
        r1, c1 = min(r_off + 3600, H), min(c_off + 3600, W)
        Z[r0:r1, c0:c1] = t[r0 - r_off:r1 - r_off, c0 - c_off:c1 - c_off]
    slope = _horn_slope_deg(Z, top, px)
    elev = Z[1:-1, 1:-1]
    tr = Affine(px, 0, left + px, 0, -px, top - px)  # grid of the interior (H-2, W-2)
    now = pd.Timestamp(C.DEM_AVAILABLE_AT)
    summary = {"tiles": [t[0] for t in tiles], "grid": [H, W], "pixel_deg": px}
    for lvl, fname in ((2, outs[0]), (3, outs[1])):
        adm = load_admin(lvl)
        shapes = [(mapping(g), i + 1) for i, g in enumerate(adm.geometry.values)]
        ids = features.rasterize(shapes, out_shape=slope.shape, transform=tr, fill=0, dtype="int32")
        m = (ids > 0) & np.isfinite(slope)
        d = pd.DataFrame({"i": ids[m], "s": slope[m], "e": elev[m]})
        agg = d.groupby("i").agg(slope_mean_deg=("s", "mean"), slope_median_deg=("s", "median"),
                                 slope_p90_deg=("s", lambda x: x.quantile(0.9)), elev_mean_m=("e", "mean"),
                                 pixel_count=("s", "size"))
        out = pd.DataFrame({"admin_pcode": adm.pcode.values}, index=np.arange(1, len(adm) + 1)).join(agg).reset_index(drop=True)
        out["pixel_count"] = out.pixel_count.fillna(0).astype("int64")  # a genuine count; stats stay NaN, never 0
        out["dem_source"] = C.DEM_SOURCE
        out["available_at"] = now
        _save(out, fname)
        log_quality(f"dem:{lvl}", out, "available_at")
        summary[f"admin{lvl}"] = {"n": len(out), "missing": int(out.slope_mean_deg.isna().sum()),
                                  "mean_deg": round(float(out.slope_mean_deg.mean()), 2),
                                  "min_deg": round(float(out.slope_mean_deg.min()), 2),
                                  "max_deg": round(float(out.slope_mean_deg.max()), 2)}
        del ids, m, d
    QUALITY["_dem"] = summary
    print("[dem]", json.dumps({k: v for k, v in summary.items() if k != "tiles"}))


# ------------------------------------------------------------------ quality report
_OLD_KEYS = {"hdx:": "", "chirps:district_daily": "chirps_district_daily", "chirps:sector_daily_sas": "chirps_sector_daily_sas",
             "chirps:seasonal": "chirps_seasonal", "chirps:baseline": "chirps_baseline_district_season",
             "chirps:crosscheck_monthly": "chirps_vs_legacy_monthly", "s2:sector_scene": "s2_sector_scene_ndvi",
             "s2:sector_seasonal": "s2_sector_seasonal", "s2:district_seasonal": "s2_district_seasonal",
             "dem:2": "dem_district_slope", "dem:3": "dem_sector_slope"}
_DATE_COL = {"date": "date", "month": "month"}


def _stem_of(key):
    for k, v in _OLD_KEYS.items():
        if key == k or (k.endswith(":") and key.startswith(k)):
            return v + key[len(k):] if k.endswith(":") else v
    return key


def regenerate_quality():
    """Rebuild quality_report.json from every parquet in data/processed/ (dupes, nulls, parse_errors,
    true zeros, dtypes), carrying forward recorded parse_errors and run-level checks."""
    p = C.PROCESSED_DIR / "quality_report.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    carried = {_stem_of(k): v.get("parse_errors", {}) for k, v in old.items() if isinstance(v, dict) and "rows" in v}
    carried.update({_stem_of(k): v.get("parse_errors", {}) for k, v in QUALITY.items() if isinstance(v, dict) and "rows" in v})
    keep = {k: v for k, v in old.items() if k.startswith(("sas:", "_"))}
    QUALITY.clear()
    for f in sorted(C.PROCESSED_DIR.glob("*.parquet")):
        df = pd.read_parquet(f)
        dc = next((c for c in ("date", "month", "available_at") if c in df.columns), None)
        log_quality(f.stem, df.drop(columns=[c for c in ("geometry_wkb",) if c in df]), dc, carried.get(f.stem, {}))
    tables = dict(QUALITY)
    issues = []
    for n, q in tables.items():
        if q["duplicates"]:
            issues.append(f"{n}: {q['duplicates']} duplicate rows")
        if any(q["parse_errors"].values()):
            issues.append(f"{n}: parse_errors {q['parse_errors']}")
        odd = [c for c, t in q["dtypes"].items() if t == "object" and q["nulls"].get(c, 0) < q["rows"]]  # all-null cols (admin0/1 district fields) are expected
        if odd:
            issues.append(f"{n}: object dtype columns {odd}")
    final = {**keep, **tables}
    final.update({k: v for k, v in QUALITY_EXTRAS.items()})
    final["_summary"] = {"generated_at": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "tables": len(tables),
                         "issues": issues, "all_clean": not issues}
    p.write_text(json.dumps(final, indent=1, default=str), encoding="utf-8")
    print(f"[quality] regenerated: tables={len(tables)} issues={len(issues)}")
    return final


QUALITY_EXTRAS: dict = {}


# ------------------------------------------------------------------ CLI
STAGES = {"sas": ingest_sas, "admin": ingest_hdx, "hdx": ingest_hdx, "chirps": ingest_chirps, "s2": ingest_s2, "dem": ingest_dem}
PUBLISHED = (["admin0", "admin1", "admin2", "admin3", "chirps_baseline_district_season", "chirps_district_daily",
              "chirps_seasonal", "chirps_sector_daily_sas", "chirps_vs_legacy_monthly", "chirps_vs_legacy_summary",
              "dem_district_slope", "dem_sector_slope", "quality_report", "s2_district_seasonal",
              "s2_sector_scene_ndvi", "s2_sector_seasonal", "sas_2024_resolution"])


def stream_all(names, cache_dir=None) -> int:
    rc = 0
    for n in names:
        try:
            obj = load_processed(n, cache=bool(cache_dir), cache_dir=cache_dir)
            shape = f"{len(obj)} rows" if hasattr(obj, "__len__") and not isinstance(obj, dict) else f"{len(obj)} keys"
            print(f"[stream] {processed_filename(n)}: {shape}")
        except IngestError as e:
            print(f"[stream] {n} FAILED: {e}")
            rc = 1
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="fetch fresh from upstream public sources -> data/processed/")
    ap.add_argument("--only", default=None, help="comma list: sas,admin,chirps,s2,dem (stream mode: published names)")
    ap.add_argument("--cache-dir", default=None, help="stream mode: keep downloaded files here")
    ap.add_argument("--full-chirps", action="store_true", help="rebuild: re-stream daily CHIRPS COGs")
    args = ap.parse_args(argv)
    if not args.rebuild:
        names = args.only.split(",") if args.only else PUBLISHED
        print(f"[stream] {C.RELEASE_BASE_URL}")
        return stream_all(names, args.cache_dir)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rc = 0
    for name in (args.only or "sas,admin,chirps,s2,dem").split(","):
        try:
            if name not in STAGES:
                raise ValueError(f"unknown stage {name!r}; choose from {sorted(STAGES)}")
            if name == "chirps":
                ingest_chirps(True, full=args.full_chirps)
            else:
                STAGES[name](True)
        except (IngestError, requests.RequestException, ValueError, KeyError, OSError) as e:
            print(f"[{name}] FAILED: {type(e).__name__}: {e}")
            rc = 1
        QUALITY_EXTRAS.update({k: v for k, v in QUALITY.items() if k.startswith("_")})
    regenerate_quality()
    return rc


if __name__ == "__main__":
    sys.exit(main())
