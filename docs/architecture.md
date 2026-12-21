# Architecture

## End-to-end flow

1. `src/ingest.py` rebuilds public tables (manual GitHub Action) and publishes them to the `data-v2` release.
2. Consumers stream those tables over HTTPS; no local data build is needed.
3. `src/train.py` turns a partner-lender extract into a calibrated Default + Churn bundle.
4. `src/scoring.py` verifies the bundle, joins district/season context, and applies `src/policy.py`.
5. The API and dashboard use that one engine. Anything uncertain goes to `MANUAL_REVIEW`.

## Modules

| Module | Responsibility |
|---|---|
| `src/config.py` | season windows, enums, gate thresholds, endpoints, release tag |
| `src/ingest.py` | source ingestion and release streaming |
| `src/features.py` | pure point-in-time feature functions, incl. `resolve_district_season_features` |
| `src/labels.py` | default and churn label rules |
| `src/policy.py` | cost cutoff, tiers, decision payload |
| `src/train.py` | contract validation, splits, gates, bundle writer |
| `src/scoring.py` | bundle verification, gate enforcement, scoring |
| `api/` | `/health`, `/predict`, `/predict_batch`, API keys, audit events |
| `dashboard/app.py` | portfolio scoring, review queue, district climate/terrain, drift |
| `frontend/` | React CSV batch scorer calling `/predict_batch` |
| `mlops/` | `drift.py` (PSI, KS, leakage AUC), `retrain.py` (stage, approve, rollback) |
| `db/` | migration, `security.py`, `seed_reference.py` |

## Database (PostgreSQL + PostGIS)

Defined in [001_init_schema.sql](../db/migrations/001_init_schema.sql). The schema is ready, but the API does not
read or write it yet; audit events are log lines only.

| Table | Holds |
|---|---|
| `district` | pcode, name, `MultiPolygon` geometry, area-proxy slope |
| `season` | season label, letter, dates, partial flag |
| `district_climate` | rain, onset, NDVI per district and season |
| `model_version` | version, status, manifest hash, gates |
| `farmer` | `farmer_hmac`, district, gender (audit only) |
| `parcel` | `parcel_hmac`, geometry, centroid `Point`, area, slope and its source |
| `application` | season, `as_of_date`, amount, reject flag |
| `input_purchase` | category, date, amount |
| `parcel_season` | crop, planted area, NDVI, clear observations |
| `loan` | principal, days past due, write-off, outcome labels |
| `score` | decision, tier, probabilities, reasons, model version |
| `review` | officer outcome and feedback |

## Point-in-time rule

A value may be used as a feature only if `available_at <= as_of_date`. Season `t` and `t+1` outcomes are labels,
never features. Training rejects extracts that violate this, and the context resolver filters on it. DEM terrain
is static (`available_at` 2000-01-01). CHIRPS daily `available_at` is date + 1 day, a configured assumption.

## Pseudonymisation and tenant isolation

- `pseudonymize_id` is HMAC-SHA256 with `ACDC_HMAC_KEY`, which lives outside the database and code. The output is
  pseudonymised, not anonymised. No national ID, phone, email or name column exists.
- Every borrower-related table carries `lender_id`, and composite foreign keys block cross-lender references.
  Row-level security is not enabled yet; the application must filter by `lender_id`.
- Each lender has its own API key.

## Staging and rollback

- Bundles are immutable directories. Deploy by setting `ACDC_MODEL_BUNDLE_DIR` and
  `ACDC_BUNDLE_MANIFEST_SHA256`; roll back by restoring the previous pair and restarting.
- `mlops/retrain.py` is **legacy-joblib-only**: `--approve` promotes, `--rollback` restores. It never touches
  `.ubj`/JSON bundles, which come from `src/train.py` (see [Modeling](modeling.md)).
- Target: rollback in under 10 minutes.

## Milestones

| Step | Delivered |
|---|---|
| `data-v1` | first public snapshot (kept as fallback) |
| `data-v2` | Sentinel-2 retry, DEM terrain, partial-season flags |
| serving refactor | one scoring engine for API, dashboard and React |
| `89b186d` | tests and API import decoupled from missing model artefacts |
| Phase 3A | training scaffold and pickle-free calibrated bundle loader |
| Phase 4A | gate and manifest enforcement, context parity, schema, auth, audit, docs |

Attribution: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
