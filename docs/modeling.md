# Modeling

No real model has been trained: there is no lender data.

## Targets

- **Default** (season `t`): more than 90 days past due, or written off.
- **Churn** (`t` → `t+1`): had credit in `t` and not active in `t+1`. Excluded: `deceased`, `moved`, `sold_land`,
  `planned_fallow`.

## Partner-lender input contract

One row per farmer and season (`.csv` or `.parquet`).

| Column | Rule |
|---|---|
| `farmer_id` | pseudonymised, non-empty |
| `season` | `2023/24-A` form; unique per farmer |
| `district` | canonical district |
| `as_of_date` | decision date, not in the future |
| `available_at` | required, <= `as_of_date` |
| `default_gt90` | 0/1 (null only for rejects) |
| `churn_next_season` | 0/1 (null if excluded or rejected) |
| `exclude_churn_reason` | optional, from the list above |
| `is_reject` | optional 0/1; rejects are never supervised targets |
| `gender`, `slope_deg` | optional; audit and slope band |

Model features must be ones the API can supply: the numeric and categorical request fields (not `Gender`,
`District`, `season`, `as_of_date`) plus `season_rain_mm`, `peak_ndvi`, `mean_ndvi`, `slope_deg`.

## Training

```powershell
venv\Scripts\python.exe -m src.train --data extract.csv --out-dir models\bundle-v1 `
  --train-seasons 2021/22-A --cal-seasons 2022/23-A --test-seasons 2023/24-A `
  --holdout-districts Bugesera Gakenke --with-context
```

| Flag | Meaning |
|---|---|
| `--data`, `--out-dir` | input and a new bundle directory (not under `api/`) |
| `--train-seasons`, `--cal-seasons`, `--test-seasons` | strictly ordered in time |
| `--holdout-districts` | never seen in training or calibration |
| `--features` | explicit feature list |
| `--margin`, `--loss`, `--med-cutoff`, `--churn-cutoff` | policy (default from env) |
| `--calibration` | `sigmoid` (default) or `isotonic` |
| `--serve-model` | `xgboost` (default) or `logistic` |
| `--with-context` | join `data-v2` context as the API does, replacing those columns |
| `--allow-leakage` | save anyway; the manifest records the failure |

## Context parity

`resolve_district_season_features` is used by training (`--with-context`) and serving. It takes the latest
complete season of the requested letter available by `as_of_date`, keeps gaps as `NaN`, and reports
`slope_source` and `is_partial_season`. Without `--with-context`, extract values are used in training while the
API uses `data-v2`, which risks training/serving skew.

## Splits and leakage

Time split (train < calibrate < test), farmers kept in one split only, whole districts held out. Leakage gate:
any single feature with AUC > 0.90 on the training split.

## Models, calibration and metrics

Logistic regression baseline and XGBoost with `scale_pos_weight` class weighting (no SMOTE), for each target.
Sigmoid or isotonic calibration fitted on the calibration split. Reported: ECE (gate <= 0.05), Brier score,
ROC-AUC, PR-AUC with a bootstrap 95% confidence interval, and holdout-district metrics.

## Policy and fairness

Cutoff = `margin / (margin + loss)`. Tier 1: low default, low churn. Tier 2: low default, high churn. Tier 3:
medium default. Tier 4: high default (human review; no automatic decline). Fairness: minimum/maximum approval
rate ratio >= 0.80 across `gender`, `district` and `slope_band`. Without policy values it is
`POLICY_UNCONFIGURED`, which is not a pass or a fail.

## Bundle and loading

`default.ubj`, `churn.ubj`, `default_params.json`, `churn_params.json`, `manifest.json`. No pickle. The loader
checks every SHA-256, optionally the manifest hash, then the gates: failed leakage, calibration or fairness
raises `ValueError` unless `ACDC_ALLOW_FAILED_GATES_SHADOW=true`. Status is always `CALIBRATED_SHADOW`.

## Drift, retraining, promotion

| Artefacts | Train | Promote / roll back |
|---|---|---|
| Calibrated bundle (`.ubj`/JSON) | `src/train.py` into a new directory | swap `ACDC_MODEL_BUNDLE_DIR` and `ACDC_BUNDLE_MANIFEST_SHA256`, restart |
| Legacy joblib only | `mlops/retrain.py` | `--approve` / `--rollback` |

`mlops/drift.py` computes PSI and KS (drift if average PSI >= 0.20 or at least half the features are KS
significant). `mlops/retrain.py` works on the **legacy joblib format only**: it stages under
`models/versions/`, gates (AUC no more than 0.005 below active, ECE <= 0.05, gender mean-score gap <= 0.10,
no leakage), promotes with `--approve <version>` and reverts with `--rollback`. Calibrated bundles are retrained
with `src/train.py` and promoted or rolled back by changing the bundle directory and manifest hash.

## Synthetic demo (not partner training)

```powershell
venv\Scripts\python.exe scripts\run_synthetic_demo.py            # temporary directory, deleted on exit
venv\Scripts\python.exe scripts\run_synthetic_demo.py --keep-out C:\temp\acdc-demo
```

A seeded, invented Rwandan-shaped extract joined to `data-v2` context goes through `src/train.py`, bundle
verification, `ScoringEngine` and `POST /predict`. It checks the plumbing only: `SYNTHETIC_DEMO — NOT FOR
LENDING DECISIONS`. Its metrics and demo cutoffs say nothing about real farmers, and it loads the bundle with
`allow_failed_gates_shadow` even if a gate fails. It writes nothing to `api/` or `models/`. Never deploy a kept
bundle. Real training uses a partner extract and the command under [Training](#training).

## Data policy

- `SYNTHETIC_DEMO`: generated data is for tests only, stays in temporary directories, and supports no claim
  about real farmers. No synthetic labels are derived from `LoanApproved`.
- Real training needs partner-lender data under a data-sharing agreement.
- Context references only, never joined to lender rows as the same people: World Bank LWH survey 2015-2018
  (`RWA_2015-2018_LWHIE_v01_M`) and NISR FinScope 2024 (`RWA-NISR-FINSCOPE-2024-v01`).

Attribution: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
