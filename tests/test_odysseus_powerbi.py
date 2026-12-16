"""Unit tests for Odysseus multivariate diagnostics, conformal prediction, PSI, and Power BI export."""

import numpy as np
import pandas as pd

from churn_decision.data import clean_telco_data
from churn_decision.odysseus import (
    business_objectives_vs_questions_table,
    compute_psi_and_ks_drift,
    compute_vif_table,
    multivariate_diagnostics,
    split_conformal_classification,
)
from churn_decision.powerbi_export import export_powerbi_star_schema
from churn_decision.prescriptive import (
    compare_retention_policies,
    evaluate_all_levers,
    run_sensitivity_analysis,
)


def _sample_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        tenure = int(rng.integers(1, 72))
        mc = float(np.round(rng.uniform(25.0, 110.0), 2))
        rows.append(
            {
                "customerID": f"ODY-{i:03d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": 1 if i % 6 == 0 else 0,
                "Partner": "Yes" if i % 3 == 0 else "No",
                "Dependents": "No",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if mc > 65 else "DSL",
                "OnlineSecurity": "No" if i % 2 == 0 else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No" if i % 2 == 0 else "Yes",
                "StreamingTV": "Yes" if mc > 75 else "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if tenure < 24 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if i % 2 == 0 else "Credit card (automatic)",
                "MonthlyCharges": mc,
                "TotalCharges": str(round(mc * tenure, 2)),
                "Churn": "Yes" if (tenure < 18 and mc > 65) else "No",
            }
        )
    return clean_telco_data(pd.DataFrame(rows))


def test_odysseus_multivariate_conformal_and_psi():
    df = _sample_df(100)
    vif = compute_vif_table(df, ["tenure", "MonthlyCharges", "TotalCharges"])
    assert len(vif) == 3
    assert np.all(vif["vif"] >= 1.0)

    mv = multivariate_diagnostics(df, ["tenure", "MonthlyCharges", "TotalCharges"])
    assert 0.0 <= mv["kmo_index"] <= 1.0
    assert mv["mahalanobis_outliers_n"] >= 0

    rng = np.random.default_rng(42)
    y_cal = rng.integers(0, 2, size=500)
    p_cal = np.clip(0.2 + 0.6 * y_cal + rng.normal(0, 0.12, 500), 0.02, 0.98)
    y_tst = rng.integers(0, 2, size=500)
    p_tst = np.clip(0.2 + 0.6 * y_tst + rng.normal(0, 0.12, 500), 0.02, 0.98)

    conf_df, summary = split_conformal_classification(p_cal, y_cal, p_tst, y_tst, alpha=0.10)
    assert len(conf_df) == 500
    assert summary["empirical_coverage"] >= 0.85

    drift = compute_psi_and_ks_drift(df.iloc[:50], df.iloc[50:], ["tenure", "MonthlyCharges"])
    assert len(drift) == 2
    assert np.all(drift["psi"] >= 0.0)

    bo_tbl = business_objectives_vs_questions_table()
    assert len(bo_tbl) == 6


def test_powerbi_star_schema_export(tmp_path):
    df = _sample_df(40)
    probs = np.linspace(0.05, 0.85, len(df))
    eval_df = evaluate_all_levers(df, probs)
    policies_df = compare_retention_policies(eval_df, budget_limit=500.0)
    sens_df = run_sensitivity_analysis(df, probs, uplift_multipliers=(1.0,), gross_margins=(0.65,))
    conf_df, _ = split_conformal_classification(probs, df["Churn"].to_numpy(), probs, alpha=0.10)
    drift_df = compute_psi_and_ks_drift(df.iloc[:20], df.iloc[20:], ["tenure", "MonthlyCharges"])
    val_df = pd.DataFrame([{"model": "LogisticRegression", "roc_auc": 0.85}])

    paths = export_powerbi_star_schema(
        df, eval_df, conf_df, policies_df, sens_df, val_df, drift_df, out_dir=tmp_path
    )
    assert len(paths) == 8
    for p in paths.values():
        assert p.exists()
