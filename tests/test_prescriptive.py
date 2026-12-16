"""Unit tests for CLV calculation, lever feasibility, and prescriptive optimization."""

import numpy as np
import pandas as pd

from churn_decision.prescriptive import (
    compare_retention_policies,
    compute_clv_from_churn_prob,
    evaluate_all_levers,
    run_sensitivity_analysis,
)


def test_clv_decreases_with_higher_churn_probability():
    charges = np.array([80.0, 80.0])
    probs = np.array([0.10, 0.60])
    clv = compute_clv_from_churn_prob(charges, probs)
    assert clv[0] > clv[1]


def test_prescriptive_respects_feasibility_and_chooses_optimal_net_gain():
    df = pd.DataFrame(
        [
            {
                "customerID": "HIGH_RISK_MTM",
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "PaymentMethod": "Electronic check",
                "TechSupport": "No",
                "OnlineSecurity": "No",
                "tenure": 3,
                "MonthlyCharges": 95.0,
            },
            {
                "customerID": "LOW_RISK_2YR",
                "Contract": "Two year",
                "InternetService": "DSL",
                "PaymentMethod": "Bank transfer (automatic)",
                "TechSupport": "Yes",
                "OnlineSecurity": "Yes",
                "tenure": 60,
                "MonthlyCharges": 25.0,
            },
        ]
    )
    probs = np.array([0.70, 0.02])
    eval_df = evaluate_all_levers(df, probs)

    # Low risk, low bill 2-yr customer should get NO_ACTION (not worth paying retention cost)
    assert eval_df.loc[1, "optimal_lever"] == "NO_ACTION"
    assert eval_df.loc[1, "optimal_net_gain"] == 0.0
    # High risk high bill should get a profitable positive-net-gain intervention
    assert eval_df.loc[0, "optimal_lever"] != "NO_ACTION"
    assert eval_df.loc[0, "optimal_net_gain"] > 0.0

    policies = compare_retention_policies(eval_df, budget_limit=20.0)
    assert len(policies) == 5

    sens = run_sensitivity_analysis(df, probs, uplift_multipliers=(0.5, 1.0), gross_margins=(0.65,))
    assert len(sens) == 2
