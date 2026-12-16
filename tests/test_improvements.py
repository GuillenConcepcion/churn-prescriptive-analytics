"""Unit tests for survival CLV, Mondrian conformal, AIPW causal, MILP, FastAPI, and semantic YAML."""

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from churn_decision.api import create_app
from churn_decision.causal import estimate_aipw_observational_ate
from churn_decision.config import DATA_PROCESSED_DIR, PROJECT_ROOT
from churn_decision.odysseus import mondrian_conformal_classification
from churn_decision.optimization import (
    run_tornado_sensitivity_analysis,
    solve_milp_retention_policy,
)
from churn_decision.prescriptive import evaluate_all_levers
from churn_decision.survival import (
    compute_weibull_conditional_clv,
    fit_weibull_mle,
    kaplan_meier_curve,
)


def test_survival_km_and_weibull_clv():
    rng = np.random.default_rng(42)
    tenure = rng.integers(1, 72, size=200)
    event = (rng.uniform(0, 1, size=200) < np.where(tenure < 12, 0.55, 0.15)).astype(int)

    km = kaplan_meier_curve(tenure, event)
    assert km["survival"].iloc[0] == 1.0
    assert (km["survival"].diff().dropna() <= 1e-12).all()

    wf = fit_weibull_mle(tenure, event)
    assert wf.shape_k > 0.0 and wf.scale_lambda > 0.0

    clv = compute_weibull_conditional_clv(
        monthly_charges=np.full(200, 75.0),
        tenure=tenure,
        calibrated_churn_prob=np.full(200, 0.30),
        weibull_fit=wf,
    )
    assert np.all(clv > 0.0)


def test_mondrian_conformal_slice_coverage():
    rng = np.random.default_rng(123)
    n = 400
    groups_cal = np.where(np.arange(n) < 200, "A", "B")
    y_cal = rng.integers(0, 2, size=n)
    p_cal = np.clip(0.25 + 0.5 * y_cal + rng.normal(0, 0.12, n), 0.02, 0.98)

    groups_tst = np.where(np.arange(n) < 200, "A", "B")
    y_tst = rng.integers(0, 2, size=n)
    p_tst = np.clip(0.25 + 0.5 * y_tst + rng.normal(0, 0.12, n), 0.02, 0.98)

    _, slice_df = mondrian_conformal_classification(
        p_cal, y_cal, groups_cal, p_tst, groups_tst, y_tst, alpha=0.10
    )
    assert set(slice_df["group"]) == {"A", "B"}
    assert (slice_df["mondrian_coverage"] >= 0.82).all()


def test_aipw_observational_ate_recovers_negative_treatment_effect():
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(0, 1, size=n)
    t_prob = 1.0 / (1.0 + np.exp(-0.5 * x))
    t = (rng.uniform(0, 1, size=n) < t_prob).astype(int)
    y_prob = 1.0 / (1.0 + np.exp(-(0.2 + 0.7 * x - 1.2 * t)))
    y = (rng.uniform(0, 1, size=n) < y_prob).astype(int)

    df = pd.DataFrame({"x": x, "cat": np.where(x > 0, "Hi", "Lo"), "T": t, "Churn": y})
    res = estimate_aipw_observational_ate(df, "T", 1, ["x"], ["cat"])
    assert res["aipw_ate_pp"] < 0.0


def test_milp_and_tornado_sensitivity():
    df = pd.DataFrame(
        [
            {
                "customerID": f"C-{i}",
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "PaymentMethod": "Electronic check",
                "TechSupport": "No",
                "OnlineSecurity": "No",
                "tenure": 4 + i,
                "MonthlyCharges": 70.0 + (i % 5) * 10.0,
            }
            for i in range(30)
        ]
    )
    probs = np.linspace(0.20, 0.75, len(df))
    eval_df = evaluate_all_levers(df, probs)

    milp_df, summ = solve_milp_retention_policy(eval_df, budget_limit=400.0, ops_capacity_limit=10)
    assert len(milp_df) == 30
    assert summ["total_cost"] <= 400.0 + 1e-6
    assert summ["ops_intensive_used"] <= 10
    assert summ["incremental_net_profit"] > 0.0

    tornado = run_tornado_sensitivity_analysis(df, probs, base_budget=400.0, base_ops_cap=10)
    assert len(tornado) == 6
    assert (tornado["swing_usd"] >= 0.0).all()


def test_fastapi_health_recommend_and_semantic_contract():
    contract_path = PROJECT_ROOT / "config" / "semantic_contract.yaml"
    assert contract_path.exists()
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    assert contract["guardrails"]["psi_critical_retrain_trigger"] == 0.25

    app = create_app(DATA_PROCESSED_DIR / "best_calibrated_model.joblib")
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    if (DATA_PROCESSED_DIR / "best_calibrated_model.joblib").exists():
        payload = {
            "customerID": "TEST-API-001",
            "tenure": 3,
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
            "TechSupport": "No",
            "OnlineSecurity": "No",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 92.5,
            "TotalCharges": 277.5,
        }
        r_rec = client.post("/v1/recommend", json=payload)
        assert r_rec.status_code == 200
        body = r_rec.json()
        assert 0.0 <= body["p_churn_calibrated"] <= 1.0
        assert body["recommended_lever"] != ""
