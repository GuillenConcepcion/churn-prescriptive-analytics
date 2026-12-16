"""FastAPI Decision Service with Pydantic V2 contracts & Conformal HITL triage."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import DATA_PROCESSED_DIR, DEFAULT_ECONOMICS
from .dashboard import DEFAULT_DASHBOARD_PATH
from .prescriptive import evaluate_all_levers

MODEL_PATH = DATA_PROCESSED_DIR / "best_calibrated_model.joblib"
DEFAULT_CONFORMAL_THRESHOLD = 0.3452  # 1 - q_hat (alpha=0.10) from validation calibration


class CustomerProfile(BaseModel):
    """Pydantic V2 input contract matching the Telco schema."""

    customerID: str = Field(default="ONLINE-001")
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: int = Field(ge=0, le=1, default=0)
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(ge=0, le=120)
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "No"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(gt=0.0, le=500.0)
    TotalCharges: float = Field(ge=0.0)
    total_charges_was_missing: int = Field(ge=0, le=1, default=0)


class DecisionResponse(BaseModel):
    """Structured prescriptive recommendation with conformal uncertainty tier."""

    customerID: str
    p_churn_calibrated: float
    conformal_set: str
    conformal_tier: str
    clv_base_usd: float
    recommended_lever: str
    expected_cost_usd: float
    expected_net_gain_usd: float
    expected_roi_pct: float
    p_churn_after: float
    hitl_review_required: bool


def create_app(model_path: Path = MODEL_PATH) -> FastAPI:
    """Create FastAPI decision application with lazy/safe model loading."""
    app = FastAPI(
        title="Odysseus Churn Prescriptive Decision API",
        version="1.0.0",
        description="Calibrated Churn Probability, Conformal Triage & Vaughan Cap. 4 Lever Engine.",
    )
    state: dict[str, object] = {"model": None, "model_path": model_path}

    def _get_model():
        if state["model"] is None:
            path = Path(state["model_path"])
            if not path.exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Model artifact not found at {path}. Run CLI pipeline first.",
                )
            state["model"] = joblib.load(path)
        return state["model"]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "churn-prescriptive-decision-api"}

    @app.get("/dashboard", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        if not DEFAULT_DASHBOARD_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Dashboard HTML not built yet. Run `uv run python -m churn_decision.dashboard`.",
            )
        return HTMLResponse(content=DEFAULT_DASHBOARD_PATH.read_text(encoding="utf-8"))

    @app.post("/v1/recommend", response_model=DecisionResponse)
    def recommend(profile: CustomerProfile) -> DecisionResponse:
        model = _get_model()
        row_df = pd.DataFrame([profile.model_dump()])
        X = row_df.drop(columns=["customerID"])
        p_cal = float(model.predict_proba(X)[0, 1])

        inc0 = (1.0 - p_cal) >= DEFAULT_CONFORMAL_THRESHOLD
        inc1 = p_cal >= DEFAULT_CONFORMAL_THRESHOLD
        if inc0 and inc1:
            c_set, c_tier, hitl = "{0, 1}", "Uncertain / Review", True
        elif inc1:
            c_set, c_tier, hitl = "{1}", "Confident Churn", False
        else:
            c_set, c_tier, hitl = "{0}", "Confident Retain", False

        ev = evaluate_all_levers(row_df, np.array([p_cal]), econ=DEFAULT_ECONOMICS).iloc[0]
        return DecisionResponse(
            customerID=profile.customerID,
            p_churn_calibrated=round(p_cal, 4),
            conformal_set=c_set,
            conformal_tier=c_tier,
            clv_base_usd=round(float(ev["clv_base"]), 2),
            recommended_lever=str(ev["optimal_lever"]),
            expected_cost_usd=round(float(ev["optimal_cost"]), 2),
            expected_net_gain_usd=round(float(ev["optimal_net_gain"]), 2),
            expected_roi_pct=round(float(ev["optimal_roi"]) * 100.0, 2),
            p_churn_after=round(float(ev["optimal_p_after"]), 4),
            hitl_review_required=hitl,
        )

    return app


app = create_app()
