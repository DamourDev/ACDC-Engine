"""ACDC-Engine REST API: /health, /predict, /predict_batch. Scoring logic lives in src/scoring.py."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", encoding="utf-8")  # before src imports: config reads env at import

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import FarmerProfile, ScoreResponse
from db.security import parse_lender_api_keys, verify_api_key
from src import config as C
from src.features import compute_legacy_erm as calculate_erm  # noqa: F401  (compatibility export)
from src.scoring import ScoringEngine, field_errors

_level = (os.environ.get("LOG_LEVEL") or "INFO").upper()
logging.basicConfig(level=_level if _level in logging.getLevelNamesMapping() else "INFO",
                    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("acdc-api")
audit_log = logging.getLogger("acdc-audit")
audit_log.setLevel(logging.INFO)  # audit events are kept whatever LOG_LEVEL says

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


def authenticate(x_api_key: Optional[str] = Header(None)) -> Optional[str]:
    """lender_id for a valid X-API-Key when ACDC_REQUIRE_AUTH=true, else None (auth off)."""
    if not C.env_flag("ACDC_REQUIRE_AUTH"):
        return None
    try:
        keys = parse_lender_api_keys(os.environ.get("ACDC_LENDER_API_KEYS"))
    except ValueError as e:
        logger.error("ACDC_LENDER_API_KEYS is invalid: %s", e)
        keys = {}
    lender_id = verify_api_key(x_api_key, keys)
    if lender_id is None:
        raise HTTPException(401, detail="missing or invalid API key")
    return lender_id


def audit(request_id: str, lender_id: Optional[str], started: float, result: dict) -> None:
    """One JSON event per scored row. Only the fields below: no keys, no borrower inputs."""
    event = {"event": "score", "timestamp": datetime.now(timezone.utc).isoformat(), "request_id": request_id,
             "lender_id": lender_id, "latency_ms": round((time.perf_counter() - started) * 1000, 2),
             **{k: result.get(k) for k in ("decision", "tier", "model_version", "model_status", "as_of_date")}}
    if "row_index" in result:
        event["row_index"] = result["row_index"]
    if "error" in result:
        event["error_code"] = result["error"]["code"]
    audit_log.info(json.dumps(event))


@app.get("/health")
def health():
    engine = app.state.engine
    return {"status": "ok", "data_release_tag": C.DATA_RELEASE_TAG, "model_version": engine.model_version,
            "model_status": engine.model_status, "policy_status": engine.policy_status}


@app.post("/predict", response_model=ScoreResponse)
def predict(profile: FarmerProfile, lender_id: Optional[str] = Depends(authenticate)):
    started = time.perf_counter()
    result = app.state.engine.score(profile)
    audit(str(uuid.uuid4()), lender_id, started, result.model_dump(mode="json"))
    return result


@app.post("/predict_batch")
def predict_batch(profiles: list[Any], lender_id: Optional[str] = Depends(authenticate)):
    started = time.perf_counter()
    if len(profiles) > MAX_BATCH_SIZE:
        raise HTTPException(422, detail=[{"loc": ["body"], "type": "batch_too_large",
                                          "msg": f"batch of {len(profiles)} exceeds the limit of {MAX_BATCH_SIZE}"}])
    results = app.state.engine.score_batch(profiles)
    request_id = str(uuid.uuid4())
    for result in results:
        audit(request_id, lender_id, started, result)
    return {"results": results}
