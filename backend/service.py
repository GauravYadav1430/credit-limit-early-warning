"""Core analytics and scikit-learn ML inference service."""

import json
import os
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from backend.schemas import FeatureContribution, PredictRequest, PredictResponse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
DATA_PATH = os.path.join(ARTIFACT_DIR, "app_data.json")
BUNDLE_PATH = os.path.join(ARTIFACT_DIR, "model_bundle.joblib")

VALID_MODELS = {"logistic_regression", "gradient_boosting", "random_forest"}


class EarlyWarningService:
    def __init__(self, data_path: str = DATA_PATH, bundle_path: str = BUNDLE_PATH):
        if not os.path.exists(data_path) or not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"Artifacts missing in '{ARTIFACT_DIR}'. Run `python ml/train_pipeline.py` first."
            )
        with open(data_path, "r", encoding="utf-8") as f:
            self.data: Dict[str, Any] = json.load(f)

        bundle = joblib.load(bundle_path)
        self.features: List[str] = bundle["features"]
        self.pipelines: Dict[str, Any] = bundle["pipelines"]
        self.explainability: Dict[str, Any] = bundle["explainability"]

        self._scored_by_month: Dict[str, List[Dict[str, Any]]] = {}
        self._scored_by_cm: Dict[str, Dict[str, Any]] = {}
        for rec in self.data["scored_records"]:
            self._scored_by_month.setdefault(rec["month"], []).append(rec)
            self._scored_by_cm[f"{rec['customer_id']}|{rec['month']}"] = rec

    def get_overview(self) -> Dict[str, Any]:
        return {
            "project": self.data["project"],
            "workbook_audit": self.data["workbook_audit"],
            "reconciliation": self.data["reconciliation"],
            "split_summary": self.data["split_summary"],
            "model_comparison": self.data["model_comparison"],
            "explainability": self.data["explainability"],
            "available_months": self.data["available_months"],
            "monthly_trends": self.data["monthly_trends"],
            "customer_ids": list(self.data["customers"].keys()),
        }

    def get_monthly_alerts(self, month: str, budget: int = 10, model: str = "logistic_regression") -> Dict[str, Any]:
        if model not in VALID_MODELS:
            raise ValueError(f"Unsupported model '{model}'. Choose from: {sorted(VALID_MODELS)}")
        if month not in self._scored_by_month:
            raise ValueError(f"Month '{month}' not found. Available: {self.data['available_months']}")
        if budget < 1 or budget > 100:
            raise ValueError("Budget must be between 1 and 100.")

        rows = self._scored_by_month[month]
        ml_top = sorted(rows, key=lambda r: r["ranks"][model])[:budget]
        base_top = sorted(rows, key=lambda r: r["ranks"]["baseline"])[:budget]

        def summarize(top_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            alerts = len(top_rows)
            confirmed = sum(1 for r in top_rows if r["outcome_status"] == "Confirmed Breach")
            non_breach = sum(1 for r in top_rows if r["outcome_status"] == "Known Non-Breach")
            unknown = alerts - confirmed - non_breach
            known = confirmed + non_breach
            return {
                "alerts_issued": alerts,
                "confirmed_breaches": confirmed,
                "known_non_breaches": non_breach,
                "unknown_or_forecast": unknown,
                "precision_known": round(confirmed / known, 4) if known else None,
                "hit_rate_all": round(confirmed / alerts, 4) if alerts else 0.0,
            }

        is_forecast = month == self.data["split_summary"]["forecast_month"]
        target_month = rows[0]["target_month"] if rows else ""

        return {
            "month": month,
            "target_month": target_month,
            "is_prospective_forecast": is_forecast,
            "budget_requested": budget,
            "eligible_customers": len(rows),
            "model_key": model,
            "ml_summary": summarize(ml_top),
            "baseline_summary": summarize(base_top),
            "ml_alerts": ml_top,
            "baseline_alerts": base_top,
        }

    def get_customer_trace(self, customer_id: str, month: Optional[str] = None) -> Dict[str, Any]:
        cid = customer_id.strip().upper()
        if cid not in self.data["customers"]:
            raise ValueError(f"Customer '{customer_id}' not found (valid: A1-A100).")

        profile = self.data["customers"][cid]
        history = self.data["customer_histories"].get(cid, [])

        if month is None:
            scored_months = [h["month"] for h in history if f"{cid}|{h['month']}" in self._scored_by_cm]
            month = scored_months[-1] if scored_months else (history[-1]["month"] if history else None)

        month_record = next((h for h in history if h["month"] == month), None)
        scored_record = self._scored_by_cm.get(f"{cid}|{month}") if month else None

        txns_current = self.data["transactions_by_cm"].get(f"{cid}|{month}", {"spend": [], "repayment": []})
        next_month = month_record["next_month"] if month_record else None
        txns_next = (
            self.data["transactions_by_cm"].get(f"{cid}|{next_month}", {"spend": [], "repayment": []})
            if next_month
            else {"spend": [], "repayment": []}
        )

        return {
            "profile": profile,
            "selected_month": month,
            "next_calendar_month": next_month,
            "month_summary": month_record,
            "scored_record": scored_record,
            "current_month_transactions": txns_current,
            "next_month_spend_transactions": txns_next["spend"],
            "full_history": history,
        }

    def predict_live(self, req: PredictRequest) -> PredictResponse:
        utilization = req.raw_spend / req.credit_limit
        repayment_gap = req.raw_spend - (req.repayment if req.has_repayment_record == 1 else 0.0)
        adjusted_spend = min(req.raw_spend, req.credit_limit)
        excess_spend = max(req.raw_spend - req.credit_limit, 0.0)

        feature_values = {
            "utilization": utilization,
            "prior_breach_rate": req.prior_breach_rate,
            "Limit": req.credit_limit,
            "repayment_gap": repayment_gap,
            "has_repayment_record": float(req.has_repayment_record),
        }
        X = pd.DataFrame([[feature_values[f] for f in self.features]], columns=self.features)

        preds = {key: round(float(pipe.predict_proba(X)[0, 1]), 4) for key, pipe in self.pipelines.items()}

        lr_intercept = self.explainability["logistic_regression_intercept"]
        contributions: List[FeatureContribution] = []
        logit = lr_intercept
        for feat_info in self.explainability["features"]:
            fname = feat_info["feature"]
            raw_v = feature_values[fname]
            z = (raw_v - feat_info["train_mean"]) / feat_info["train_std"]
            impact = z * feat_info["lr_coef"]
            logit += impact
            contributions.append(
                FeatureContribution(
                    feature=fname,
                    label=feat_info["label"],
                    raw_value=round(raw_v, 4),
                    z_score=round(z, 4),
                    coefficient=feat_info["lr_coef"],
                    log_odds_impact=round(impact, 4),
                )
            )

        primary_prob = preds["logistic_regression"]
        if primary_prob >= 0.85:
            tier, action = "CRITICAL", "Immediate credit risk outreach & temporary over-limit authorization check."
        elif primary_prob >= 0.65:
            tier, action = "HIGH", "Include in top monthly alert queue; send proactive limit-utilization advisory."
        elif primary_prob >= 0.40:
            tier, action = "MODERATE", "Monitor mid-cycle spend velocity; no immediate analyst intervention needed."
        else:
            tier, action = "LOW", "Standard automated monitoring; reserve analyst budget for higher-risk tiers."

        return PredictResponse(
            derived_features={
                "utilization": round(utilization, 4),
                "adjusted_spend": round(adjusted_spend, 2),
                "excess_spend": round(excess_spend, 2),
                "repayment_gap": round(repayment_gap, 2),
            },
            predictions=preds,
            primary_model="logistic_regression",
            primary_probability=primary_prob,
            risk_tier=tier,
            recommended_action=action,
            logistic_regression_logit=round(logit, 4),
            feature_contributions=contributions,
        )