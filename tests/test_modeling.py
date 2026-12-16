"""Unit tests for hypothesis feature builder and calibration/modeling utilities."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from churn_decision.data import clean_telco_data
from churn_decision.modeling import build_model_pipeline, expected_calibration_error


def _make_sample_clean_df(n: int = 50) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "customerID": f"CUST-{i:03d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": 1 if i % 5 == 0 else 0,
                "Partner": "Yes" if i % 3 == 0 else "No",
                "Dependents": "No",
                "tenure": 0 if i == 0 else (i % 60) + 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if i % 2 == 0 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes" if i % 4 == 0 else "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes" if i % 3 == 0 else "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if i % 3 != 0 else "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if i % 2 == 0 else "Credit card (automatic)",
                "MonthlyCharges": 45.0 + (i % 10) * 5.0,
                "TotalCharges": " " if i == 0 else str((45.0 + (i % 10) * 5.0) * ((i % 60) + 1)),
                "Churn": "Yes" if i % 4 == 0 else "No",
            }
        )
    return clean_telco_data(pd.DataFrame(rows))


def test_pipeline_fits_and_predicts_without_leakage():
    df = _make_sample_clean_df()
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"]

    pipe = build_model_pipeline(LogisticRegression(max_iter=500), scale_numeric=True)
    pipe.fit(X.iloc[:35], y.iloc[:35])
    probs = pipe.predict_proba(X.iloc[35:])[:, 1]
    assert len(probs) == 15
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_expected_calibration_error_zero_for_perfect_bins():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y_true, y_prob, n_bins=5) == 0.0
