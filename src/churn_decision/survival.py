"""Survival analysis (Kaplan-Meier & Weibull MLE) for realistic tenure-aware CLV."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import DEFAULT_ECONOMICS, BusinessEconomics


@dataclass(frozen=True)
class WeibullFit:
    """Fitted Weibull survival distribution parameters: S(t) = exp(-(t / scale)^shape)."""

    shape_k: float
    scale_lambda: float
    log_likelihood: float
    n_obs: int
    n_events: int


def kaplan_meier_curve(tenure: np.ndarray, event: np.ndarray) -> pd.DataFrame:
    """Compute non-parametric Kaplan-Meier survival curve S(t) with Greenwood SE."""
    t_arr = np.maximum(np.asarray(tenure, dtype=float), 0.5)
    e_arr = np.asarray(event, dtype=int)
    unique_times = np.sort(np.unique(t_arr[e_arr == 1]))

    surv = 1.0
    greenwood_sum = 0.0
    rows = [{"time": 0.0, "at_risk": len(t_arr), "events": 0, "survival": 1.0, "se": 0.0}]

    for t in unique_times:
        at_risk = int(np.sum(t_arr >= t))
        events = int(np.sum((t_arr == t) & (e_arr == 1)))
        if at_risk > 0:
            surv *= 1.0 - (events / at_risk)
            if at_risk > events:
                greenwood_sum += events / (at_risk * (at_risk - events))
        se = float(surv * np.sqrt(greenwood_sum))
        rows.append(
            {
                "time": float(t),
                "at_risk": at_risk,
                "events": events,
                "survival": float(surv),
                "se": se,
            }
        )
    return pd.DataFrame(rows)


def fit_weibull_mle(tenure: np.ndarray, event: np.ndarray) -> WeibullFit:
    """Fit right-censored Weibull survival model via Maximum Likelihood.

    Survival function: S(t) = exp(-(t / lambda)^k)
    Hazard function:   h(t) = (k / lambda) * (t / lambda)^(k - 1)
    - k < 1 indicates decreasing hazard over time (infant mortality in early tenure 0-6m).
    - k = 1 reduces to constant exponential hazard.
    """
    t = np.maximum(np.asarray(tenure, dtype=float), 0.5)
    e = np.asarray(event, dtype=float)

    def neg_log_lik(params: np.ndarray) -> float:
        log_k, log_lam = params
        k = np.exp(log_k)
        lam = np.exp(log_lam)
        ratio = np.clip(t / lam, 1e-9, 1e6)
        ll = np.sum(e * (np.log(k) - np.log(lam) + (k - 1.0) * np.log(ratio)) - (ratio**k))
        return -float(ll)

    res = minimize(neg_log_lik, x0=np.array([0.0, np.log(60.0)]), method="BFGS")
    k_hat = float(np.exp(res.x[0]))
    lam_hat = float(np.exp(res.x[1]))
    return WeibullFit(
        shape_k=k_hat,
        scale_lambda=lam_hat,
        log_likelihood=-float(res.fun),
        n_obs=len(t),
        n_events=int(np.sum(e)),
    )


def compute_weibull_conditional_clv(
    monthly_charges: np.ndarray,
    tenure: np.ndarray,
    calibrated_churn_prob: np.ndarray,
    weibull_fit: WeibullFit,
    econ: BusinessEconomics = DEFAULT_ECONOMICS,
) -> np.ndarray:
    """Compute tenure-conditioned Weibull CLV scaled by individual calibrated risk.

    Uses conditional Weibull survival S(t0 + tau | t0) = S(t0 + tau) / S(t0),
    adjusted proportionally by individual calibrated hazard multiplier relative to
    the baseline cohort hazard so both non-constant aging (k != 1) and individual
    ML risk discrimination enter CLV.
    """
    t0 = np.maximum(np.asarray(tenure, dtype=float), 0.5)
    mc = np.asarray(monthly_charges, dtype=float)
    p_i = np.clip(np.asarray(calibrated_churn_prob, dtype=float), 0.005, 0.995)

    k = weibull_fit.shape_k
    lam = weibull_fit.scale_lambda

    # Baseline 12-month conditional cumulative hazard for each customer's current tenure t0
    h0_12m = ((t0 + 12.0) / lam) ** k - (t0 / lam) ** k
    # Individual implied 12-month cumulative hazard from calibrated probability p_i
    hi_12m = -np.log(1.0 - p_i)
    # Individual proportional hazard multiplier (clipped for numerical stability)
    hazard_mult = np.clip(hi_12m / np.maximum(h0_12m, 1e-4), 0.15, 6.0)

    tau = np.arange(1, econ.clv_horizon_months + 1, dtype=float)[:, None]  # (H, 1)
    cum_haz_base = ((t0[None, :] + tau) / lam) ** k - (t0[None, :] / lam) ** k
    cond_surv = np.exp(-hazard_mult[None, :] * cum_haz_base)

    discount = (1.0 + econ.monthly_discount_rate) ** tau
    monthly_margin = econ.gross_margin_rate * mc[None, :]
    return np.sum((monthly_margin * cond_surv) / discount, axis=0)
