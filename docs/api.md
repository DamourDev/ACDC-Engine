# API

Interactive schema: `/docs` on a running server. Source: `api/schemas.py`, `api/main.py`.

## `GET /health` (public)

```json
{"status": "ok", "data_release_tag": "data-v2", "model_version": "none",
 "model_status": "NO_MODEL_LOADED", "policy_status": "POLICY_UNCONFIGURED"}
```

## `POST /predict`

Body: one applicant. All fields are optional; unknown fields are rejected (422).

| Field | Type / bounds |
|---|---|
| `Gender` | `Male`, `Female` |
| `Education` | `Bachelors`, `High School`, `Masters`, `PhD` |
| `EmploymentType` | `Salaried`, `Self-Employed`, `Unemployed` |
| `District` | one of the 30 districts below |
| `CreditScore` | 300 to 850 |
| `CoPayment_Days` | 0 to 90 |
| `Age` | 18 to 100 |
| `Income` | >= 0 |
| `LoanAmount` | > 0 |
| `YearsExperience` | >= 0 |
| `SeasonA_Transactions`, `SeasonB_Transactions`, `SeasonC_Transactions` | >= 0 |
| `as_of_date` | `YYYY-MM-DD`, not in the future; default today |
| `season` | `A`, `B`, `C` or `2023/24-A` form; context lookup only; default derived from `as_of_date` |

Before a season starts, `as_of_date` may fall in the previous season's months; send `season` to name the
season being financed.

Districts: Nyarugenge, Gasabo, Kicukiro, Nyanza, Gisagara, Nyaruguru, Huye, Nyamagabe, Ruhango, Muhanga,
Kamonyi, Karongi, Rutsiro, Rubavu, Nyabihu, Ngororero, Rusizi, Nyamasheke, Rulindo, Gakenke, Musanze, Burera,
Gicumbi, Rwamagana, Nyagatare, Gatsibo, Kayonza, Kirehe, Ngoma, Bugesera.

Response:

| Field | Values |
|---|---|
| `decision` | `RECOMMEND`, `MANUAL_REVIEW` |
| `tier` | 1, 2, 3, 4 or null |
| `p_default`, `p_churn` | 0 to 1 or null |
| `reasons` | list of codes |
| `model_version` | string |
| `model_status` | `LEGACY_PROTOTYPE`, `CALIBRATED_SHADOW`, `NO_MODEL_LOADED` |
| `as_of_date` | date |
| `policy_status` | `POLICY_CONFIGURED`, `POLICY_UNCONFIGURED` |

## Thin files: null versus zero

An applicant is a thin file when `Gender`, `Education`, `EmploymentType`, `District` or `CreditScore` is missing,
or all three season transaction fields are missing. `0.0` is an observed value; omitted or `null` is not.
Thin files return 200, `MANUAL_REVIEW`, null tier and probabilities, `INSUFFICIENT_TELEMETRY` (plus
`MODEL_NOT_LOADED` if no model).

## `POST /predict_batch`

Body: a JSON array, at most `ACDC_MAX_BATCH_SIZE` (default 500). Returns `{"results": [...]}` in input order.
Each item has `row_index` plus either the response fields or
`{"error": {"code": "VALIDATION_ERROR" | "SCORING_ERROR", "details": [...]}}`. One bad row does not fail the
batch. The dashboard and React app drop CSV columns that are not request fields before scoring (the React app
also does not forward `season`).

## Status codes

| Code | When |
|---|---|
| 200 | scored, including `MANUAL_REVIEW` |
| 401 | `ACDC_REQUIRE_AUTH=true` and `X-API-Key` missing or unknown |
| 422 | invalid body on `/predict`; non-array or over-cap batch (`batch_too_large`). Errors never echo values |

## Authentication

Local demos use `ACDC_REQUIRE_AUTH=false`. Authenticated pilots keep `X-API-Key` strictly behind a server-side
proxy or backend-for-frontend (BFF) that adds the header. Never put a key in the React app or in a `VITE_*`
variable: both are readable by every visitor. The proxy must authenticate its own users.

## Reason codes

| Code | Meaning |
|---|---|
| `INSUFFICIENT_TELEMETRY` | thin file |
| `MODEL_NOT_LOADED` | no model artefacts |
| `LEGACY_PROTOTYPE_MODEL` | legacy model, not used for risk |
| `CHURN_MODEL_PENDING` | no churn probability |
| `DEFAULT_MODEL_PENDING` | no default probability |
| `POLICY_UNCONFIGURED` | cutoffs not set |
| `CREDIT_SCORE_LOW` / `CREDIT_SCORE_FAIR` / `CREDIT_SCORE_GOOD` | below 580 / 580-669 / 670+ |
| `LOAN_TO_INCOME_HIGH` / `LOAN_TO_INCOME_OK` | loan over income (or income 0) / otherwise |
| `DQ_INCOME_OR_LOAN_AMOUNT_MISSING` | income or loan amount absent |
| `COPAYMENT_DELAY_HIGH` / `COPAYMENT_DELAY_LOW` | over 15 days / otherwise |
| `DQ_COPAYMENT_DELAY_MISSING` | delay absent |
| `STEEP_TERRAIN_AREA_PROXY_DEM` / `MODERATE_TERRAIN_AREA_PROXY_DEM` | district slope >= 20° / below |
| `DQ_TERRAIN_UNAVAILABLE` | no district slope |
| `DQ_MODEL_FEATURE_IMPUTED` | a model feature was missing |
| `DQ_CONTEXT_PARTIAL_SEASON` | model used a partial season |
| `DQ_CONTEXT_UNAVAILABLE` | context tables could not be loaded |

The descriptive bands are configured values; they never set a tier.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `FRONTEND_URL` | `http://localhost:5173,http://127.0.0.1:5173` | comma-separated CORS origins |
| `LOG_LEVEL` | `INFO` | log level (audit events always log) |
| `ACDC_MAX_BATCH_SIZE` | 500 | batch cap |
| `ACDC_DATA_RELEASE_TAG` | `data-v2` | data snapshot |
| `ACDC_DATA_URL` | release URL | alternative data base URL |
| `ACDC_MODEL_BUNDLE_DIR` | unset | calibrated bundle |
| `ACDC_BUNDLE_MANIFEST_SHA256` | unset | pinned manifest hash |
| `ACDC_REQUIRE_MANIFEST_SHA256` | `false` (`true` in compose and example) | require the pin |
| `ACDC_ALLOW_FAILED_GATES_SHADOW` | `false` | load a failed bundle for shadow study |
| `ACDC_MODEL_SHA256`, `ACDC_METRICS_SHA256` | unset | pin legacy artefacts |
| `ACDC_MARGIN`, `ACDC_LOSS`, `ACDC_MED_CUTOFF`, `ACDC_CHURN_CUTOFF` | unset | policy |
| `ACDC_REQUIRE_AUTH` | `false` (`true` in compose and example) | require `X-API-Key` |
| `ACDC_LENDER_API_KEYS` | unset | `lender_id:key,...` |
| `ACDC_HMAC_KEY` | unset | pseudonymisation key (`db/security.py`) |
| `DATABASE_URL` | unset | `db/seed_reference.py` |
| `DATAGOVRW_*` | unset | SAS download |

The React app takes its API address from `VITE_API_URL` (default `http://127.0.0.1:8000`).

## Audit events

Logger `acdc-audit`, one JSON line per scored row: `event`, `timestamp`, `request_id`, `lender_id`,
`latency_ms`, `decision`, `tier`, `model_version`, `model_status`, `as_of_date`, plus `row_index` and
`error_code` for batches. No keys or applicant inputs.

## Latency

SLA p95 <= 500 ms. Latest FastAPI `TestClient` p95: 35.4 ms (a prior run recorded 14.5 ms). Both are in-process
with no network, not load tests.

Attribution: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
