"""Hypothesis-driven feature engineering grounded in Vaughan (Chapters 3 & 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

PROTECTION_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]

STREAMING_COLS = ["StreamingTV", "StreamingMovies"]

ENGINEERED_NUMERIC_COLS = [
    "service_count",
    "protection_bundle_count",
    "streaming_bundle_count",
    "avg_charge_per_service",
    "implied_monthly_rate_diff",
    "log_total_charges",
]

ENGINEERED_BINARY_COLS = [
    "is_month_to_month",
    "is_manual_payment",
    "is_fiber_no_support",
    "is_early_tenure_high_bill",
    "has_partner_or_dependents",
]

TENURE_COHORT_LABELS = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]


def build_hypothesis_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise business-hypothesis features without target leakage.

    Each engineered variable maps to a behavioral or operational hypothesis from
    Chapters 3 & 4 (switching costs, budget constraints, price-shock salience,
    payment friction, and early-tenure expectations).
    """
    out = df.copy()

    out["service_count"] = sum((out[c] == "Yes").astype(int) for c in SERVICE_COLS)
    out["protection_bundle_count"] = sum((out[c] == "Yes").astype(int) for c in PROTECTION_COLS)
    out["streaming_bundle_count"] = sum((out[c] == "Yes").astype(int) for c in STREAMING_COLS)

    out["avg_charge_per_service"] = out["MonthlyCharges"] / (out["service_count"] + 1.0)

    safe_tenure = np.maximum(out["tenure"].to_numpy(dtype=float), 1.0)
    hist_avg_charge = np.where(
        out["tenure"] > 0,
        out["TotalCharges"].to_numpy(dtype=float) / safe_tenure,
        out["MonthlyCharges"].to_numpy(dtype=float),
    )
    out["implied_monthly_rate_diff"] = out["MonthlyCharges"].to_numpy(dtype=float) - hist_avg_charge
    out["log_total_charges"] = np.log1p(np.maximum(out["TotalCharges"].to_numpy(dtype=float), 0.0))

    out["is_month_to_month"] = (out["Contract"] == "Month-to-month").astype(int)
    out["is_manual_payment"] = (out["PaymentMethod"] == "Electronic check").astype(int)
    out["is_fiber_no_support"] = (
        (out["InternetService"] == "Fiber optic")
        & (out["TechSupport"] == "No")
        & (out["OnlineSecurity"] == "No")
    ).astype(int)
    out["is_early_tenure_high_bill"] = (
        (out["tenure"] <= 6) & (out["MonthlyCharges"] >= 70.0)
    ).astype(int)
    out["has_partner_or_dependents"] = (
        (out["Partner"] == "Yes") | (out["Dependents"] == "Yes")
    ).astype(int)

    out["tenure_cohort"] = pd.cut(
        out["tenure"],
        bins=[-1, 6, 12, 24, 48, 120],
        labels=TENURE_COHORT_LABELS,
    ).astype(str)

    return out


class HypothesisFeatureBuilder(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer wrapper for `build_hypothesis_features`."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> HypothesisFeatureBuilder:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return build_hypothesis_features(X)
