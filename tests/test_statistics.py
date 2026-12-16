"""Unit tests for descriptive, inferential, power, and microsegment statistics."""

import numpy as np
import pandas as pd

from churn_decision.statistics import (
    compute_ab_test_sample_size,
    descriptive_numeric_summary,
    inferential_categorical_tests,
    inferential_numeric_tests,
    wilson_ci,
)


def test_wilson_ci_bounds():
    low, high = wilson_ci(30, 100)
    assert 0.0 < low < 0.30 < high < 1.0


def test_numeric_and_categorical_inferential_tests():
    rng = np.random.default_rng(42)
    n = 200
    churn = np.array([1] * 60 + [0] * 140)
    tenure = np.where(churn == 1, rng.normal(10, 4, n), rng.normal(38, 8, n))
    contract = np.where(churn == 1, "Month-to-month", "Two year")
    df = pd.DataFrame({"tenure": tenure, "Contract": contract, "Churn": churn})

    desc = descriptive_numeric_summary(df, ["tenure"], group_col="Churn")
    assert len(desc) == 3

    num_inf = inferential_numeric_tests(df, ["tenure"])
    assert num_inf.loc[0, "welch_p"] < 1e-6
    assert num_inf.loc[0, "mann_whitney_p"] < 1e-6
    assert bool(num_inf.loc[0, "significant_fdr_05"]) is True

    cat_inf = inferential_categorical_tests(df, ["Contract"])
    assert cat_inf.loc[0, "cramers_v"] > 0.8
    assert bool(cat_inf.loc[0, "significant_fdr_05"]) is True


def test_ab_power_sample_size_increases_for_smaller_mde():
    res_large = compute_ab_test_sample_size(0.265, 0.06)
    res_small = compute_ab_test_sample_size(0.265, 0.03)
    assert res_small["n_per_arm"] > res_large["n_per_arm"]
