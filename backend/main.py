"""FastAPI backend serving ML predictions, alert prioritization, traceability, and the web UI."""

import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import PredictRequest, PredictResponse
from backend.service import EarlyWarningService

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = FastAPI(
    title="Credit Limit Early Warning API",
    description=(
        "Full-stack ML decision-support API built by Gaurav Yadav (NIT Jalandhar | AIRKRIT INDIA Pvt. Ltd.) "
        "predicting next-month credit-limit breaches under fixed analyst alert budgets (5, 10, 20)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = EarlyWarningService()


@app.get("/api/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "models_loaded": list(service.pipelines.keys()),
        "available_months": len(service.data["available_months"]),
    }


@app.get("/api/overview", tags=["Analytics"])
def get_overview():
    return service.get_overview()


@app.get("/api/alerts", tags=["Prioritization"])
def get_alerts(
    month: str = Query("2006-03", description="Calendar month YYYY-MM (2006-01 to 2006-12)"),
    budget: int = Query(10, ge=1, le=50, description="Monthly alert budget (e.g. 5, 10, 20)"),
    model: str = Query("logistic_regression", description="logistic_regression | gradient_boosting | random_forest"),
):
    try:
        return service.get_monthly_alerts(month=month, budget=budget, model=model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/customer/{customer_id}", tags=["Traceability"])
def get_customer_trace(
    customer_id: str,
    month: Optional[str] = Query(None, description="Optional YYYY-MM focus month"),
):
    try:
        return service.get_customer_trace(customer_id=customer_id, month=month)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/predict", response_model=PredictResponse, tags=["Live ML Inference"])
def predict_live(payload: PredictRequest):
    return service.predict_live(payload)


if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))