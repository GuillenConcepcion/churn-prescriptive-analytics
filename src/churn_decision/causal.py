"""Observational Causal Inference via Cross-Fitted Doubly Robust AIPW + Placebo Test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import RANDOM_STATE


def estimate_aipw_observational_ate(
    df: pd.DataFrame,
    treatment_col: str,
    treatment_positive_value: str | int,
    confounder_num_cols: list[str],
    confounder_cat_cols: list[str],
    outcome_col: str = "Churn",
    n_splits: int = 5,
    clip_propensity: float = 0.05,
    random_state: int = RANDOM_STATE,
) -> dict[str, float | int | str]:
    """Estimate Average Treatment Effect (ATE) on Churn using Cross-Fitted AIPW.

    Doubly Robust score for each unit i:
      psi_i = (mu1(X_i) - mu0(X_i))
              + T_i * (Y_i - mu1(X_i)) / e(X_i)
              - (1 - T_i) * (Y_i - mu0(X_i)) / (1 - e(X_i))

    Consistent if EITHER the propensity score model e(X) OR the outcome models
    mu0(X), mu1(X) are correctly specified.
    """
    sub = df.dropna(subset=[treatment_col, outcome_col] + confounder_num_cols + confounder_cat_cols).copy()
    T = (sub[treatment_col] == treatment_positive_value).astype(int).to_numpy()
    Y = sub[outcome_col].astype(float).to_numpy()
    X = sub[confounder_num_cols + confounder_cat_cols]

    naive_diff = float(Y[T == 1].mean() - Y[T == 0].mean())

    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), confounder_num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), confounder_cat_cols),
        ]
    )

    e_hat = np.zeros(len(sub), dtype=float)
    mu1_hat = np.zeros(len(sub), dtype=float)
    mu0_hat = np.zeros(len(sub), dtype=float)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, val_idx in cv.split(X, T):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        T_tr, Y_tr = T[train_idx], Y[train_idx]

        # Propensity model e(X) = P(T=1 | X)
        ps_pipe = Pipeline(
            [
                ("prep", prep),
                ("clf", LogisticRegression(max_iter=1500, random_state=random_state)),
            ]
        )
        ps_pipe.fit(X_tr, T_tr)
        e_hat[val_idx] = np.clip(ps_pipe.predict_proba(X_va)[:, 1], clip_propensity, 1.0 - clip_propensity)

        # Outcome models mu1(X) = E[Y | X, T=1], mu0(X) = E[Y | X, T=0]
        m1_pipe = Pipeline(
            [
                ("prep", prep),
                ("clf", LogisticRegression(max_iter=1500, random_state=random_state)),
            ]
        )
        m0_pipe = Pipeline(
            [
                ("prep", prep),
                ("clf", LogisticRegression(max_iter=1500, random_state=random_state)),
            ]
        )
        m1_pipe.fit(X_tr.iloc[T_tr == 1], Y_tr[T_tr == 1])
        m0_pipe.fit(X_tr.iloc[T_tr == 0], Y_tr[T_tr == 0])

        mu1_hat[val_idx] = m1_pipe.predict_proba(X_va)[:, 1]
        mu0_hat[val_idx] = m0_pipe.predict_proba(X_va)[:, 1]

    psi = (
        (mu1_hat - mu0_hat)
        + T * (Y - mu1_hat) / e_hat
        - (1 - T) * (Y - mu0_hat) / (1.0 - e_hat)
    )
    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    ci_low = ate - 1.96 * se
    ci_high = ate + 1.96 * se

    # Relative risk reduction implied by AIPW ATE over control baseline E[Y(0)]
    y0_mean = float(np.mean(mu0_hat))
    implied_rrr = -ate / y0_mean if y0_mean > 0 else 0.0

    return {
        "treatment": f"{treatment_col}=={treatment_positive_value}",
        "n_total": len(sub),
        "n_treated": int(np.sum(T)),
        "naive_diff_pp": 100.0 * naive_diff,
        "aipw_ate_pp": 100.0 * ate,
        "aipw_se_pp": 100.0 * se,
        "aipw_ci95_low_pp": 100.0 * ci_low,
        "aipw_ci95_high_pp": 100.0 * ci_high,
        "selection_bias_pp": 100.0 * (naive_diff - ate),
        "implied_rrr": float(implied_rrr),
        "mean_propensity": float(np.mean(e_hat)),
    }
