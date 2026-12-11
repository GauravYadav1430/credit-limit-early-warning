"""Pydantic schemas for the Credit Limit Early Warning REST API."""

from typing import Dict, List, Literal
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    raw_spend: float = Field(..., ge=0, description="Total raw monthly spend in INR", examples=[1418502.23])
    credit_limit: float = Field(..., gt=0, description="Assigned credit card limit in INR", examples=[100001.0])
    repayment: float = Field(0.0, ge=0, description="Total recorded monthly repayment in INR", examples=[420420.35])
    has_repayment_record: Literal[0, 1] = Field(1, description="1 if a repayment record exists in month t, else 0")
    prior_breach_rate: float = Field(
        0.0, ge=0.0, le=1.0, description="Historical breach rate strictly before month t (0.0 to 1.0)", examples=[0.8889]
    )


class FeatureContribution(BaseModel):
    feature: str
    label: str
    raw_value: float
    z_score: float
    coefficient: float
    log_odds_impact: float


class PredictResponse(BaseModel):
    derived_features: Dict[str, float]
    predictions: Dict[str, float]
    primary_model: str
    primary_probability: float
    risk_tier: Literal["CRITICAL", "HIGH", "MODERATE", "LOW"]
    recommended_action: str
    logistic_regression_logit: float
    feature_contributions: List[FeatureContribution]