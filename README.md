# ACDC-Engine

Season-aware credit decision support for smallholder farmers in Rwanda: separate **default** and **churn** risk,
point-in-time open data, a human manual-review queue, and no automated declines.

**Status: pre-pilot.** There is no partner-lender data yet, so there is no valid Rwandan model and no valid
Rwandan result.

## Context

- Agriculture employs 56.3% of the workforce (subsistence included) but receives only ~5.6% of lending
  (target: 10% by 2029).
- BNR, released 27 August 2026 (end-June 2026 data): agriculture is 17% of MFI lending and the District SACCO
  NPL ratio is 3.3%.
- FinScope 2024 puts formal credit use at 24%.

## Architecture

```mermaid
flowchart LR
  S[HDX / CHIRPS / Sentinel-2 / DEM / SAS] -->|src.ingest| R[(GitHub Release data-v2)]
  L[Partner lender extract] -->|src.train| B[Calibrated bundle + manifest]
  R --> F[src.features]
  F --> E[src.scoring + src.policy]
  B --> E
  E --> A[FastAPI]
  E --> D[Streamlit dashboard]
  A --> W[React app]
  R -->|db/seed_reference.py| P[(PostgreSQL + PostGIS)]
```

## Quickstart (no manual downloads)

Python 3.13. Open data is streamed from the `data-v2` release on first use and cached in `data/cache/`.

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m uvicorn api.main:app --reload          # API: http://127.0.0.1:8000/docs
venv\Scripts\python.exe -m streamlit run dashboard/app.py         # dashboard
cd frontend; npm install; npm run dev                             # React app: http://localhost:5173
```

Authentication is off unless `ACDC_REQUIRE_AUTH=true`. [.env.example](.env.example) turns it on, and the React
app sends no API key, so local demos use `ACDC_REQUIRE_AUTH=false`. In an authenticated pilot, `X-API-Key`
is added only by a server-side proxy or backend-for-frontend (BFF), never by browser code or a `VITE_*`
variable.

Latency: the latest FastAPI `TestClient` p95 is 35.4 ms (earlier run 14.5 ms; SLA <= 500 ms; in-process, not
a load test).

Containers (PostGIS + API): copy `.env.example` to `.env`, set `POSTGRES_PASSWORD` and `ACDC_LENDER_API_KEYS`,
then `docker compose up --build`.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | ingestion, features, labels, policy, training, scoring |
| `api/` | FastAPI service and request/response schemas |
| `dashboard/`, `frontend/` | Streamlit pilot dashboard, React batch scorer |
| `mlops/` | drift checks, staged retraining and rollback |
| `db/` | SQL migration, pseudonymisation and API keys, reference seeding |
| `tests/`, `docs/` | tests and documentation |

## Safety posture

| Label | Meaning |
|---|---|
| `NO_MODEL_LOADED` | no artefacts present; every applicant goes to `MANUAL_REVIEW` |
| `LEGACY_PROTOTYPE` | old US loan-approval model; no risk is reported; `MANUAL_REVIEW` |
| `CALIBRATED_SHADOW` | verified bundle that passed its gates; shadow use only |
| `POLICY_UNCONFIGURED` | margin, loss and cutoffs not set; nothing is recommended |

Bundles that failed leakage, calibration or fairness gates are refused by default.

## Tests

```powershell
venv\Scripts\python.exe -m pytest tests/
```

## Documentation

- [Architecture](docs/architecture.md)
- [Data](docs/data.md)
- [API](docs/api.md)
- [Modeling](docs/modeling.md)
- [Compliance and pilot](docs/compliance-and-pilot.md)

## Open-data attribution

- Administrative boundaries: HDX `cod-ab-rwa`, National Institute of Statistics of Rwanda (CC BY-IGO).
- Rainfall: CHIRPS v3.0, Climate Hazards Center, UC Santa Barbara.
- Imagery: Sentinel-2 C1 L2A (contains modified Copernicus Sentinel data 2023-2024).
- Terrain: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
- Agricultural survey: National Institute of Statistics of Rwanda (NISR), Seasonal Agricultural Survey (SAS)
  2024, via data.gov.rw. Dataset IDs are resolved; download is pending the contact variables, so no SAS records
  are included yet.
