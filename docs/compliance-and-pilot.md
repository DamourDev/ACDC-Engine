# Compliance and pilot

Engineering checklist, not legal advice. Have counsel confirm it before any personal data is processed.

## Rwanda Law No. 058/2021

| Requirement | State |
|---|---|
| Treat HMAC-keyed data as pseudonymised personal data, not anonymised | design rule |
| No research exemption assumed; a lawful basis is needed for every use | open |
| Register controller/processor with NCSA | open |
| Store in Rwanda; separate NCSA authorisation for storage or transfer outside | open |
| Human oversight of declines; no solely automated decisions (Art. 21) | engine never declines; review process open |
| Breach notice to NCSA within 48 hours; full report within 72 hours | procedure open |

## Security checklist

| Control | State |
|---|---|
| Per-lender API keys, constant-time check | done (enable with `ACDC_REQUIRE_AUTH=true`) |
| Keyed HMAC identifiers, key outside the database | helper done; key management open |
| Tenant column and composite keys | done; row-level security open |
| No untrusted `.joblib`: Phase 3 bundles are pickle-free | done; pin legacy files with `ACDC_MODEL_SHA256`, `ACDC_METRICS_SHA256` |
| Audit of decisions, reasons, version, reviewer | log events done; reasons and reviewer not persisted yet |
| TLS in transit | open (terminate at a proxy) |
| Encryption at rest | open (disk or database level) |
| Rate limiting and key rotation procedure | open |

## Blockers before real training and pilot (Phases 3B / 4B)

1. Partner lender and data-sharing agreement; 4-6 seasons including rejected applications.
2. NCSA registration and Rwanda-resident hosting.
3. Lender-provided margin, loss and tier cutoffs.
4. SAS 2024 contact variables for download.
5. Parcel polygons for parcel-level slope and NDVI.
6. Named reviewers and an appeal process.

## Season A 2028A shadow-mode pilot

Proposed: one full Season A (Sep-Feb) alongside a partner lender.

Protocol:

1. Freeze and pin the bundle and policy before the season.
2. Score each application; the lender decides by its existing process. Scores trigger no action.
3. Send `MANUAL_REVIEW` cases to the review queue and record outcomes.
4. Run drift checks monthly and review fairness by gender, district and slope band.
5. Collect loan-officer feedback on reason codes and errors.
6. Join outcomes once labels mature (90 days after final due date; churn after `t+1`).

Exit criteria:

- p95 latency <= 500 ms under expected load.
- 100% of `RECOMMEND` responses carry at least 2 reason codes.
- Drift monitoring ran for the whole season and alerts were handled.
- The manual review queue was worked, with recorded outcomes.
- Loan-officer feedback collected.
- Leakage, calibration (ECE <= 0.05) and fairness (>= 0.80) gates hold on the season's outcomes.

Attribution: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
