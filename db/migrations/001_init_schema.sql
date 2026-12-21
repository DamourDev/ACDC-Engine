-- ACDC-Engine schema v1: 12 tables. Idempotent. No direct identifiers are stored anywhere:
-- borrowers and parcels are keyed by HMAC-SHA256 hex digests computed outside the database (db/security.py).
BEGIN;

CREATE EXTENSION IF NOT EXISTS postgis;

-- ------------------------------------------------------------ public reference data
CREATE TABLE IF NOT EXISTS district (
    district_pcode  TEXT PRIMARY KEY,
    district_name   TEXT NOT NULL UNIQUE,
    province        TEXT,
    area_sqkm       DOUBLE PRECISION CHECK (area_sqkm >= 0),
    geom            GEOMETRY(MultiPolygon, 4326),
    slope_mean_deg  DOUBLE PRECISION CHECK (slope_mean_deg >= 0 AND slope_mean_deg < 90),
    slope_source    TEXT NOT NULL DEFAULT 'missing' CHECK (slope_source IN ('area_proxy_dem', 'missing')),
    available_at    TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_district_geom ON district USING GIST (geom);

CREATE TABLE IF NOT EXISTS season (
    season_label       TEXT PRIMARY KEY CHECK (season_label ~ '^[0-9]{4}/[0-9]{2}-[ABC]$'),
    season_letter      TEXT NOT NULL CHECK (season_letter IN ('A', 'B', 'C')),
    agri_year          INTEGER NOT NULL,
    start_date         DATE NOT NULL,
    end_date           DATE NOT NULL CHECK (end_date > start_date),
    is_partial_season  BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS district_climate (
    district_pcode     TEXT NOT NULL REFERENCES district,
    season_label       TEXT NOT NULL REFERENCES season,
    season_rain_mm     DOUBLE PRECISION CHECK (season_rain_mm >= 0),
    rain_onset         DATE,
    peak_ndvi          DOUBLE PRECISION CHECK (peak_ndvi BETWEEN -1 AND 1),
    mean_ndvi          DOUBLE PRECISION CHECK (mean_ndvi BETWEEN -1 AND 1),
    is_partial_season  BOOLEAN NOT NULL DEFAULT FALSE,
    available_at       TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (district_pcode, season_label)
);
CREATE INDEX IF NOT EXISTS idx_climate_available ON district_climate (available_at);

CREATE TABLE IF NOT EXISTS model_version (
    model_version    TEXT PRIMARY KEY,
    model_status     TEXT NOT NULL CHECK (model_status IN
                       ('LEGACY_PROTOTYPE', 'CALIBRATED_SHADOW', 'NO_MODEL_LOADED')),
    manifest_sha256  TEXT CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    gates            JSONB,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ------------------------------------------------------------ tenant data (lender_id on every row;
-- composite foreign keys stop a row of one lender referencing another lender's row)
CREATE TABLE IF NOT EXISTS farmer (
    lender_id       TEXT NOT NULL,
    farmer_hmac     TEXT NOT NULL CHECK (farmer_hmac ~ '^[0-9a-f]{64}$'),
    district_pcode  TEXT NOT NULL REFERENCES district,
    gender          TEXT CHECK (gender IN ('Male', 'Female')),   -- fairness audit only
    available_at    TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (lender_id, farmer_hmac)
);

CREATE TABLE IF NOT EXISTS parcel (
    lender_id       TEXT NOT NULL,
    parcel_hmac     TEXT NOT NULL CHECK (parcel_hmac ~ '^[0-9a-f]{64}$'),
    farmer_hmac     TEXT NOT NULL,
    district_pcode  TEXT NOT NULL REFERENCES district,
    geom            GEOMETRY(MultiPolygon, 4326),
    centroid        GEOMETRY(Point, 4326),
    area_ha         DOUBLE PRECISION CHECK (area_ha >= 0),
    slope_deg       DOUBLE PRECISION CHECK (slope_deg >= 0 AND slope_deg < 90),
    slope_source    TEXT NOT NULL DEFAULT 'missing'
                      CHECK (slope_source IN ('parcel_dem', 'area_proxy_dem', 'missing')),
    available_at    TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (lender_id, parcel_hmac),
    FOREIGN KEY (lender_id, farmer_hmac) REFERENCES farmer
);
CREATE INDEX IF NOT EXISTS idx_parcel_geom ON parcel USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_parcel_farmer ON parcel (lender_id, farmer_hmac);

CREATE TABLE IF NOT EXISTS application (
    lender_id         TEXT NOT NULL,
    application_id    UUID NOT NULL DEFAULT gen_random_uuid(),
    farmer_hmac       TEXT NOT NULL,
    season_label      TEXT NOT NULL REFERENCES season,
    as_of_date        DATE NOT NULL,
    requested_amount  NUMERIC(14, 2) CHECK (requested_amount >= 0),
    is_reject         SMALLINT NOT NULL DEFAULT 0 CHECK (is_reject IN (0, 1)),
    available_at      TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (lender_id, application_id),
    FOREIGN KEY (lender_id, farmer_hmac) REFERENCES farmer
);
CREATE INDEX IF NOT EXISTS idx_application_farmer ON application (lender_id, farmer_hmac, season_label);

CREATE TABLE IF NOT EXISTS input_purchase (
    lender_id      TEXT NOT NULL,
    purchase_id    UUID NOT NULL DEFAULT gen_random_uuid(),
    farmer_hmac    TEXT NOT NULL,
    season_label   TEXT NOT NULL REFERENCES season,
    category       TEXT NOT NULL CHECK (category IN
                     ('seed', 'fertilizer', 'equipment', 'labor', 'working_capital', 'other')),
    purchase_date  DATE NOT NULL,
    amount         NUMERIC(14, 2) NOT NULL CHECK (amount >= 0),
    available_at   TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (lender_id, purchase_id),
    FOREIGN KEY (lender_id, farmer_hmac) REFERENCES farmer
);
CREATE INDEX IF NOT EXISTS idx_purchase_farmer ON input_purchase (lender_id, farmer_hmac, available_at);

CREATE TABLE IF NOT EXISTS parcel_season (
    lender_id             TEXT NOT NULL,
    parcel_hmac           TEXT NOT NULL,
    season_label          TEXT NOT NULL REFERENCES season,
    crop                  TEXT CHECK (crop IN ('maize', 'beans', 'irish_potato', 'cassava', 'sorghum', 'rice',
                            'wheat', 'banana', 'sweet_potato', 'soybean', 'other')),
    planted_area_ha       DOUBLE PRECISION CHECK (planted_area_ha >= 0),
    peak_ndvi             DOUBLE PRECISION CHECK (peak_ndvi BETWEEN -1 AND 1),
    clear_satellite_obs   INTEGER CHECK (clear_satellite_obs >= 0),
    available_at          TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (lender_id, parcel_hmac, season_label),
    FOREIGN KEY (lender_id, parcel_hmac) REFERENCES parcel
);

CREATE TABLE IF NOT EXISTS loan (
    lender_id              TEXT NOT NULL,
    loan_id                UUID NOT NULL DEFAULT gen_random_uuid(),
    application_id         UUID NOT NULL,
    principal              NUMERIC(14, 2) NOT NULL CHECK (principal >= 0),
    disbursed_at           DATE,
    final_due_date         DATE,
    dpd_max                INTEGER CHECK (dpd_max >= 0),
    written_off            SMALLINT CHECK (written_off IN (0, 1)),
    default_gt90           SMALLINT CHECK (default_gt90 IN (0, 1)),
    churn_next_season      SMALLINT CHECK (churn_next_season IN (0, 1)),
    exclude_churn_reason   TEXT CHECK (exclude_churn_reason IN ('deceased', 'moved', 'sold_land', 'planned_fallow')),
    available_at           TIMESTAMPTZ NOT NULL,   -- when the outcome fields became known
    PRIMARY KEY (lender_id, loan_id),
    FOREIGN KEY (lender_id, application_id) REFERENCES application
);
CREATE INDEX IF NOT EXISTS idx_loan_application ON loan (lender_id, application_id);

CREATE TABLE IF NOT EXISTS score (
    lender_id       TEXT NOT NULL,
    score_id        UUID NOT NULL DEFAULT gen_random_uuid(),
    application_id  UUID NOT NULL,
    model_version   TEXT NOT NULL REFERENCES model_version,
    decision        TEXT NOT NULL CHECK (decision IN ('RECOMMEND', 'MANUAL_REVIEW')),
    tier            SMALLINT CHECK (tier IN (1, 2, 3, 4)),
    p_default       DOUBLE PRECISION CHECK (p_default BETWEEN 0 AND 1),
    p_churn         DOUBLE PRECISION CHECK (p_churn BETWEEN 0 AND 1),
    reasons         TEXT[] NOT NULL,
    as_of_date      DATE NOT NULL,
    available_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (lender_id, score_id),
    FOREIGN KEY (lender_id, application_id) REFERENCES application
);
CREATE INDEX IF NOT EXISTS idx_score_application ON score (lender_id, application_id);

CREATE TABLE IF NOT EXISTS review (
    lender_id       TEXT NOT NULL,
    review_id       UUID NOT NULL DEFAULT gen_random_uuid(),
    score_id        UUID NOT NULL,
    reviewer_ref    TEXT NOT NULL,   -- opaque staff reference, not a name or contact detail
    outcome         TEXT NOT NULL CHECK (outcome IN ('APPROVED', 'DECLINED', 'DEFERRED')),
    feedback        TEXT,            -- must not contain direct identifiers (enforced by procedure)
    available_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (lender_id, review_id),
    FOREIGN KEY (lender_id, score_id) REFERENCES score
);
CREATE INDEX IF NOT EXISTS idx_review_score ON review (lender_id, score_id);

COMMIT;
