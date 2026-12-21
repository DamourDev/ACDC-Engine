# Data

## `data-v2` inventory

17 assets, about 3.2 MB: 14 tables plus 3 report files. Base URL:
<https://github.com/DamourDev/ACDC-Engine/releases/tag/data-v2>

| Asset | Contents |
|---|---|
| `admin0.parquet` | country boundary (1) |
| `admin1.parquet` | provinces (5) |
| `admin2.parquet` | districts (30) |
| `admin3.parquet` | sectors (416) |
| `chirps_district_daily.parquet` | daily district rain, 2018-09 onward |
| `chirps_sector_daily_sas.parquet` | daily sector rain over the SAS 2024 window |
| `chirps_seasonal.parquet` | seasonal totals and onset, district and sector |
| `chirps_baseline_district_season.parquet` | 2018-09 to 2023-08 mean and std |
| `chirps_vs_legacy_monthly.parquet` | 2000-2014 cross-check with the legacy rainfall CSV |
| `s2_sector_scene_ndvi.parquet` | per-scene sector NDVI |
| `s2_sector_seasonal.parquet` | sector seasonal NDVI |
| `s2_district_seasonal.parquet` | district seasonal NDVI |
| `dem_district_slope.parquet` | district slope and elevation |
| `dem_sector_slope.parquet` | sector slope and elevation |
| `quality_report.json` | schema, null and range checks |
| `chirps_vs_legacy_summary.json` | cross-check statistics |
| `sas_2024_resolution.csv` | SAS dataset IDs and download status |

## Sources and licences

| Source | URL | Terms |
|---|---|---|
| HDX `cod-ab-rwa` (NISR) | <https://data.humdata.org/dataset/cod-ab-rwa> | CC BY-IGO |
| CHIRPS v3.0 (Source Cooperative mirror) | <https://data.source.coop/wfp/chirps-sat-daily/collection.geoparquet> | provider terms (Climate Hazards Center); cite CHIRPS v3 |
| Sentinel-2 C1 L2A (Earth Search) | <https://earth-search.aws.element84.com/v1> | Copernicus Sentinel free, full and open data terms |
| Copernicus DEM GLO-30 (AWS Open Data) | <https://copernicus-dem-30m.s3.amazonaws.com> | Copernicus DEM licence; notice below |
| NISR SAS 2024 | <https://data.gov.rw> | portal terms; attribution to NISR |

Confirm each provider's current terms before commercial use.

## Seasons

Canonical windows: **A: Sep-Feb, B: Mar-Jun, C: Jul-Aug**. NISR's nominal season C runs to September; September
is assigned to A so the calendar is partitioned. Labels look like `2023/24-A`.

`is_partial_season` is true for `2024/25-A`, which holds September 2024 only. Context lookup by season letter
prefers complete seasons.

## CHIRPS

v3.0 is used because v2 ends after December 2026.

`rain_onset`: first day with a 3-day total of at least 20 mm and no 7-day dry run (<1 mm) in the following 21
days. District-level missingness: `2023/24-A` 0%, `2023/24-B` 0%, `2023/24-C` 100% (96.7-100% across the
historical C seasons), `2024/25-A` 83.3%. A missing onset is not a zero.

Legacy cross-check (2000-2014): correlation 0.791 and MAE 28.9 mm over 5,400 district-months.

## Sentinel-2

C1 L2A, read from 80 m overviews, with the processing-baseline 04.00+ offset applied and SCL classes 4 and 5
kept. Cloud gaps stay `NaN`: 7 sectors have no clear observation in Season `2023/24-B` and 87 in `2024/25-A`.

## Terrain

GLO-30, 6 tiles (S02/S03 by E028/E029/E030). District mean slope 13.0° (4.2°-21.5°); sector mean 13.6°
(1.7°-26.3°); none missing. District values are an area proxy (`area_proxy_dem`), not a parcel measurement
(`parcel_dem`, which needs parcel polygons); absent values are `missing`.

## SAS 2024

12 dataset IDs are resolved from the data.gov.rw catalogue. Download is `SKIPPED_NO_CONTACT_VARS` until all of
`DATAGOVRW_NAME`, `DATAGOVRW_EMAIL`, `DATAGOVRW_PHONE`, `DATAGOVRW_USAGE_TYPE`, `DATAGOVRW_PURPOSES` are set.
They are sent to data.gov.rw with the download request. Set them locally in `.env` or as repository secrets.

## Not used

- **Meteo Rwanda:** station records need a data request; none has been made.
- **Google Earth Engine:** needs an account and credentials, which would break the zero-setup path.

## `data-v1` fallback

Set `ACDC_DATA_RELEASE_TAG=data-v1`. It has no DEM tables, so terrain is reported as unavailable.

## Refreshing

GitHub → Actions → **Refresh open data snapshot** (`refresh-data.yml`) → *Run workflow*, with `release_tag`
(default `data-v2`). It rebuilds, runs feature tests and uploads `data/processed/*`. Publishing to an existing
tag replaces its files, so use a new tag to keep the current snapshot. Locally: `python -m src.ingest --rebuild`.

## Legacy files: do not use for modeling

| File / step | Flaw |
|---|---|
| `loan_risk_prediction_dataset.csv` | US `LoanApproved` target; not Rwandan repayment or churn data; districts assigned at random |
| old transaction join | 74.5% of rows lost their seasonal transactions and were zero-filled |
| old slope feature | random uniform values, not terrain |
| old retraining split | near-identical clones in both train and test (leakage) |
| `Rwanda Rainfall.csv` | ends 2014; flat 11.8 mm cells and duplicated months; cross-check only |

Attribution: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
