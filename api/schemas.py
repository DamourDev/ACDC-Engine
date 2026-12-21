"""Strict Pydantic v2 request/response contract. Enums come from src/config.py."""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import config as C

DistrictName = Literal[C.DISTRICTS]
GenderName = Literal[C.GENDERS]
EducationLevel = Literal[C.EDUCATION_LEVELS]
EmploymentKind = Literal[C.EMPLOYMENT_TYPES]


class FarmerProfile(BaseModel):
    """One applicant. Core fields are optional so thin files route to MANUAL_REVIEW, not 422."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra={"examples": [{
        "Gender": "Male", "Education": "High School", "EmploymentType": "Self-Employed", "District": "Gasabo",
        "CreditScore": 650, "CoPayment_Days": 12, "Age": 34, "Income": 150000, "LoanAmount": 500000,
        "YearsExperience": 5, "SeasonA_Transactions": 120}]})

    Gender: Optional[GenderName] = None
    Education: Optional[EducationLevel] = None
    EmploymentType: Optional[EmploymentKind] = None
    District: Optional[DistrictName] = None
    CreditScore: Optional[float] = Field(None, ge=300, le=850)
    CoPayment_Days: Optional[float] = Field(None, ge=0, le=90)
    Age: Optional[float] = Field(None, ge=18, le=100)
    Income: Optional[float] = Field(None, ge=0)
    LoanAmount: Optional[float] = Field(None, gt=0)
    YearsExperience: Optional[float] = Field(None, ge=0)
    SeasonA_Transactions: Optional[float] = Field(None, ge=0)
    SeasonB_Transactions: Optional[float] = Field(None, ge=0)
    SeasonC_Transactions: Optional[float] = Field(None, ge=0)
    as_of_date: Optional[date] = None
    # Context lookup only (never a model feature): "A"/"B"/"C" or a label such as "2023/24-A".
    season: Optional[str] = Field(None, pattern=r"^(\d{4}/\d{2}-)?[ABC]$")

    @field_validator("as_of_date")
    @classmethod
    def _not_future(cls, v):
        if v is not None and v > date.today():
            raise ValueError("as_of_date cannot be in the future")
        return v


class ScoreResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    decision: Literal[C.DECISIONS]
    tier: Optional[Literal[C.TIERS]] = None
    p_default: Optional[float] = Field(None, ge=0, le=1)
    p_churn: Optional[float] = Field(None, ge=0, le=1)
    reasons: list[str]
    model_version: str
    model_status: Literal["LEGACY_PROTOTYPE", "CALIBRATED_SHADOW", "NO_MODEL_LOADED"]
    as_of_date: date
    policy_status: Literal["POLICY_CONFIGURED", "POLICY_UNCONFIGURED"]
