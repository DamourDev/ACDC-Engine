"""ACDC-Engine REST API: /health, /predict, /predict_batch. Scoring logic lives in src/scoring.py."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", encoding="utf-8")  # before src imports: config reads env at import

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import FarmerProfile, ScoreResponse
from src import config as C
from src.features import compute_legacy_erm as calculate_erm  # noqa: F401  (compatibility export)
from src.scoring import ScoringEngine, field_errors

_level = (os.environ.get("LOG_LEVEL") or "INFO").upper()
logging.basicConfig(level=_level if _level in logging.getLevelNamesMapping() else "INFO",
                    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("acdc-api")

DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
ORIGINS = [o.strip().rstrip("/") for o in (os.environ.get("FRONTEND_URL") or DEFAULT_ORIGINS).split(",")
           if o.strip()]
MAX_BATCH_SIZE = int(os.environ.get("ACDC_MAX_BATCH_SIZE") or 500)

app = FastAPI(title="ACDC-Engine — Farmer Credit Scoring API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_credentials="*" not in ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["*"])
app.state.engine = ScoringEngine()


@app.exception_handler(RequestValidationError)
def on_validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": field_errors(exc.errors())})


@app.get("/health")
def health():
    engine = app.state.engine
    return {"status": "ok", "data_release_tag": C.DATA_RELEASE_TAG, "model_version": engine.model_version,
            "model_status": engine.model_status, "policy_status": engine.policy_status}


@app.post("/predict", response_model=ScoreResponse)
def predict(profile: FarmerProfile):
    result = app.state.engine.score(profile)
    logger.info("scored: decision=%s tier=%s", result.decision, result.tier)
    return result


@app.post("/predict_batch")
def predict_batch(profiles: list[Any]):
    if len(profiles) > MAX_BATCH_SIZE:
        raise HTTPException(422, detail=[{"loc": ["body"], "type": "batch_too_large",
                                          "msg": f"batch of {len(profiles)} exceeds the limit of {MAX_BATCH_SIZE}"}])
    return {"results": app.state.engine.score_batch(profiles)}
