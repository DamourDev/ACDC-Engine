"""Pseudonymisation and per-lender API keys. Keys come from the environment, never from code or the DB."""
from __future__ import annotations

import hashlib
import hmac
import os
from typing import Optional


def pseudonymize_id(raw_id: str, key: Optional[str] = None) -> str:
    """HMAC-SHA256 hex digest of an identifier. Pseudonymised (re-linkable with the key), NOT anonymised."""
    key = key if key is not None else os.environ.get("ACDC_HMAC_KEY")
    if not key or not key.strip():
        raise RuntimeError("ACDC_HMAC_KEY is unset or blank; refusing to pseudonymise")
    raw_id = str(raw_id).strip() if raw_id is not None else ""
    if not raw_id:
        raise ValueError("raw_id is empty")
    return hmac.new(key.encode("utf-8"), raw_id.encode("utf-8"), hashlib.sha256).hexdigest()


def parse_lender_api_keys(raw: Optional[str]) -> dict:
    """"lender_id:key,lender_id:key" -> {lender_id: key}. Errors never include key material."""
    keys: dict = {}
    for position, item in enumerate((raw or "").split(","), 1):
        if not item.strip():
            continue
        lender_id, _, key = item.strip().partition(":")
        lender_id, key = lender_id.strip(), key.strip()
        if not lender_id or not key:
            raise ValueError(f"entry {position} is not 'lender_id:key'")
        if lender_id in keys or key in keys.values():
            raise ValueError(f"entry {position} repeats a lender_id or key")
        keys[lender_id] = key
    return keys


def verify_api_key(provided: Optional[str], configured: dict) -> Optional[str]:
    """lender_id owning `provided`, else None. Constant-time comparison against every configured key."""
    if not provided:
        return None
    candidate, match = provided.encode("utf-8"), None
    for lender_id, key in configured.items():
        if hmac.compare_digest(candidate, key.encode("utf-8")):
            match = lender_id
    return match
