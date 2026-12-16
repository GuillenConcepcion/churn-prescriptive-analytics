"""Prescriptive Decision Engine grounded in Vaughan (Chapters 3 & 4).

Translates calibrated churn probabilities P(churn | x) into Customer Lifetime Value
(CLV) and Expected Net Profit across Physical and Human retention levers, enabling
personalized action selection and budget-constrained policy comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DEFAULT_ECONOMICS, BusinessEconomics


@dataclass(frozen=True)
class RetentionLever:
    """Definition of an actionable retention lever with causal hypothesis & cost."""

    name: str
    lever_category: str  # "Baseline", "Physical/Product", "Human/Restriction", "Human/Preference"
    mechanism: str
    relative_risk_reduction_base: float
    uptake_probability: float
    fixed_cost: float
    monthly_discount_pct: float = 0.0
    monthly_flat_cost: float = 0.0
    duration_months: int = 0


LEVER_CATALOG: list[RetentionLever] = [
    RetentionLever(
        name="NO_ACTION",
        lever_category="Baseline",
        mechanism="Status quo (do not intervene when retention cost exceeds CLV gain)",
        relative_risk_reduction_base=0.0,
        uptake_probability=1.0,
        fixed_cost=0.0,
    ),
    RetentionLever(
        name="HUMAN_PREFERENCE_LOSS_FRAME",
        lever_category="Human/Preference",
        mechanism="Loss-aversion framing + tenure benefit reminder (near-zero cost nudge)",
        relative_risk_reduction_base=0.09,
        uptake_probability=0.85,
        fixed_cost=3.5,
    ),
    RetentionLever(
        name="PHYSICAL_TECH_AUTOPAY_MIGRATION",
        lever_category="Physical/Product",
        mechanism="Eliminate monthly manual payment friction via 1-click Auto-Pay + $5 credit",
        relative_risk_reduction_base=0.16,
        uptake_probability=0.55,
        fixed_cost=7.0,
    ),
    RetentionLever(
        name="HUMAN_RESTRICTION_DISCOUNT_15",
        lever_category="Human/Restriction",
        mechanism="15% price discount for 6 months relaxing customer budget constraint",
        relative_risk_reduction_base=0.25,
        uptake_probability=0.75,
        fixed_cost=4.0,
        monthly_discount_pct=0.15,
        duration_months=6,
    ),
    RetentionLever(
        name="PHYSICAL_BUNDLE_SECURITY_SUPPORT",
        lever_category="Physical/Product",
        mechanism="6-month TechSupport + OnlineSecurity bundle (raises switching cost & quality)",
        relative_risk_reduction_base=0.28,
        uptake_probability=0.65,
        fixed_cost=3.0,
        monthly_flat_cost=6.0,
        duration_months=6,
    ),
    RetentionLever(
        name="HUMAN_RESTRICTION_CONTRACT_LOCK",
        lever_category="Human/Restriction",
        mechanism="1-year contract upgrade with $10/mo loyalty credit (lock-in + price relief)",
        relative_risk_reduction_base=0.40,
        uptake_probability=0.45,
        fixed_cost=5.0,
        monthly_flat_cost=10.0,
        duration_months=12,
    ),
]


def compute_clv_from_churn_prob(
    monthly_charges: np.ndarray,
    churn_prob: np.ndarray,
    econ: BusinessEconomics = DEFAULT_ECONOMICS,
) -> np.ndarray:
    """Compute discounted expected CLV over `econ.clv_horizon_months`.

    Interprets `churn_prob` as the period churn probability, deriving monthly
    survival probability s = (1 - p)^(1/12). Sums discounted gross margin across
    the horizon t = 1..H.
    """
    p_clipped = np.clip(churn_prob, 0.005, 0.995)
    monthly_survival = (1.0 - p_clipped) ** (1.0 / 12.0)

    t = np.arange(1, econ.clv_horizon_months + 1, dtype=float)[:, None]
    discount_factors = (1.0 + econ.monthly_discount_rate) ** t
    # Shape: (H, N)
    survival_curve = monthly_survival[None, :] ** t
    monthly_margin = econ.gross_margin_rate * monthly_charges[None, :]
    return np.sum((monthly_margin * survival_curve) / discount_factors, axis=0)


def _is_lever_feasible(df: pd.DataFrame, lever_name: str) -> np.ndarray:
    """Check operational eligibility constraints for each lever (Vaughan Cap. 4)."""
    n = len(df)
    if lever_name == "NO_ACTION":
        return np.ones(n, dtype=bool)
    if lever_name == "HUMAN_PREFERENCE_LOSS_FRAME":
        return np.ones(n, dtype=bool)
    if lever_name == "PHYSICAL_TECH_AUTOPAY_MIGRATION":
        return (df["PaymentMethod"] == "Electronic check").to_numpy()
    if lever_name == "HUMAN_RESTRICTION_DISCOUNT_15":
        return (df["MonthlyCharges"] >= 35.0).to_numpy()
    if lever_name == "PHYSICAL_BUNDLE_SECURITY_SUPPORT":
        has_internet = (df["InternetService"] != "No").to_numpy()
        missing_protection = (
            (df["TechSupport"] == "No") | (df["OnlineSecurity"] == "No")
        ).to_numpy()
        return has_internet & missing_protection
    if lever_name == "HUMAN_RESTRICTION_CONTRACT_LOCK":
        return (df["Contract"] == "Month-to-month").to_numpy()
    raise ValueError(f"Unknown lever: {lever_name}")


def _effective_relative_risk_reduction(
    df: pd.DataFrame,
    lever: RetentionLever,
    uplift_multiplier: float = 1.0,
) -> np.ndarray:
    """Model heterogeneous treatment sensitivity aligned with Chapter 4 hypotheses."""
    n = len(df)
    base = lever.relative_risk_reduction_base * lever.uptake_probability * uplift_multiplier
    if lever.name == "NO_ACTION":
        return np.zeros(n, dtype=float)

    modifier = np.ones(n, dtype=float)
    if lever.name == "HUMAN_RESTRICTION_DISCOUNT_15":
        # High-bill customers exhibit stronger price elasticity
        modifier = np.where(df["MonthlyCharges"] >= 75.0, 1.15, 0.90)
    elif lever.name == "PHYSICAL_BUNDLE_SECURITY_SUPPORT":
        # Fiber users without support benefit most from technical protection
        is_fiber = (df["InternetService"] == "Fiber optic").to_numpy()
        modifier = np.where(is_fiber, 1.20, 0.85)
    elif lever.name == "HUMAN_RESTRICTION_CONTRACT_LOCK":
        # Early-tenure customers show higher marginal benefit from lock-in
        modifier = np.where(df["tenure"] <= 12, 1.10, 0.90)

    return np.clip(base * modifier, 0.0, 0.75)


def evaluate_all_levers(
    df: pd.DataFrame,
    calibrated_churn_probs: np.ndarray,
    econ: BusinessEconomics = DEFAULT_ECONOMICS,
    uplift_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Evaluate expected CLV, cost, net profit, and ROI of every lever per customer."""
    monthly_charges = df["MonthlyCharges"].to_numpy(dtype=float)
    p_base = np.clip(calibrated_churn_probs, 0.005, 0.995)
    clv_base = compute_clv_from_churn_prob(monthly_charges, p_base, econ=econ)

    result = pd.DataFrame(
        {
            "customerID": df["customerID"].to_numpy() if "customerID" in df.columns else np.arange(len(df)),
            "Contract": df["Contract"].to_numpy(),
            "InternetService": df["InternetService"].to_numpy(),
            "PaymentMethod": df["PaymentMethod"].to_numpy(),
            "tenure": df["tenure"].to_numpy(),
            "MonthlyCharges": monthly_charges,
            "p_churn_base": p_base,
            "clv_base": clv_base,
        }
    )

    net_gain_cols: list[str] = []
    for lever in LEVER_CATALOG:
        feasible = _is_lever_feasible(df, lever.name)
        rrr = _effective_relative_risk_reduction(df, lever, uplift_multiplier=uplift_multiplier)
        p_after = np.where(feasible, p_base * (1.0 - rrr), p_base)
        clv_after = compute_clv_from_churn_prob(monthly_charges, p_after, econ=econ)

        # Expected intervention cost scales with uptake probability for variable incentives
        expected_var_cost = (
            lever.uptake_probability
            * lever.duration_months
            * (lever.monthly_discount_pct * monthly_charges + lever.monthly_flat_cost)
        )
        cost = np.where(feasible, lever.fixed_cost + expected_var_cost, np.inf)
        if lever.name == "NO_ACTION":
            cost = np.zeros(len(df), dtype=float)

        net_gain = np.where(feasible, (clv_after - clv_base) - cost, -np.inf)
        result[f"p_after__{lever.name}"] = p_after
        result[f"cost__{lever.name}"] = cost
        result[f"net_gain__{lever.name}"] = net_gain
        net_gain_cols.append(f"net_gain__{lever.name}")

    gain_matrix = result[net_gain_cols].to_numpy()
    best_idx = np.argmax(gain_matrix, axis=1)
    lever_names = [lv.name for lv in LEVER_CATALOG]

    result["optimal_lever"] = [lever_names[i] for i in best_idx]
    result["optimal_net_gain"] = gain_matrix[np.arange(len(df)), best_idx]
    result["optimal_cost"] = [
        float(result.loc[row_i, f"cost__{lever_names[col_i]}"])
        for row_i, col_i in enumerate(best_idx)
    ]
    result["optimal_p_after"] = [
        float(result.loc[row_i, f"p_after__{lever_names[col_i]}"])
        for row_i, col_i in enumerate(best_idx)
    ]
    result["optimal_roi"] = np.where(
        result["optimal_cost"] > 0,
        result["optimal_net_gain"] / result["optimal_cost"],
        0.0,
    )
    return result


def compare_retention_policies(
    lever_eval_df: pd.DataFrame,
    budget_limit: float | None = None,
) -> pd.DataFrame:
    """Compare Status Quo, Blanket Predictive Targeting, Uniform Lever, and Vaughan Optimal."""
    n = len(lever_eval_df)
    base_clv = float(lever_eval_df["clv_base"].sum())
    base_churn = float(lever_eval_df["p_churn_base"].mean())

    policies: list[dict[str, object]] = []

    # 1. Status Quo
    policies.append(
        {
            "policy": "1. Status Quo (No Action)",
            "customers_targeted": 0,
            "target_rate_pct": 0.0,
            "total_cost": 0.0,
            "incremental_gross_clv": 0.0,
            "incremental_net_profit": 0.0,
            "roi_pct": 0.0,
            "expected_churn_after": base_churn,
            "churn_reduction_pp": 0.0,
        }
    )

    # 2. Naive Predictive Rule: give 15% discount to top 30% highest churn risk (ignoring profitability!)
    top30_cutoff = float(np.quantile(lever_eval_df["p_churn_base"], 0.70))
    mask_top30 = (lever_eval_df["p_churn_base"] >= top30_cutoff) & np.isfinite(
        lever_eval_df["net_gain__HUMAN_RESTRICTION_DISCOUNT_15"]
    )
    cost_top30 = float(
        lever_eval_df.loc[mask_top30, "cost__HUMAN_RESTRICTION_DISCOUNT_15"].sum()
    )
    net_top30 = float(
        lever_eval_df.loc[mask_top30, "net_gain__HUMAN_RESTRICTION_DISCOUNT_15"].sum()
    )
    p_after_top30 = np.where(
        mask_top30,
        lever_eval_df["p_after__HUMAN_RESTRICTION_DISCOUNT_15"],
        lever_eval_df["p_churn_base"],
    )
    policies.append(
        {
            "policy": "2. Predictive-Only (15% Discount to Top 30% Risk)",
            "customers_targeted": int(mask_top30.sum()),
            "target_rate_pct": 100.0 * float(mask_top30.mean()),
            "total_cost": cost_top30,
            "incremental_gross_clv": net_top30 + cost_top30,
            "incremental_net_profit": net_top30,
            "roi_pct": 100.0 * net_top30 / cost_top30 if cost_top30 > 0 else 0.0,
            "expected_churn_after": float(np.mean(p_after_top30)),
            "churn_reduction_pp": 100.0 * (base_churn - float(np.mean(p_after_top30))),
        }
    )

    # 3. Uniform Best Low-Cost Lever (Loss-Frame to all with positive net gain)
    mask_lf = lever_eval_df["net_gain__HUMAN_PREFERENCE_LOSS_FRAME"] > 0
    cost_lf = float(lever_eval_df.loc[mask_lf, "cost__HUMAN_PREFERENCE_LOSS_FRAME"].sum())
    net_lf = float(lever_eval_df.loc[mask_lf, "net_gain__HUMAN_PREFERENCE_LOSS_FRAME"].sum())
    p_after_lf = np.where(
        mask_lf,
        lever_eval_df["p_after__HUMAN_PREFERENCE_LOSS_FRAME"],
        lever_eval_df["p_churn_base"],
    )
    policies.append(
        {
            "policy": "3. Uniform Behavioral Nudge (Loss-Frame if Net > $0)",
            "customers_targeted": int(mask_lf.sum()),
            "target_rate_pct": 100.0 * float(mask_lf.mean()),
            "total_cost": cost_lf,
            "incremental_gross_clv": net_lf + cost_lf,
            "incremental_net_profit": net_lf,
            "roi_pct": 100.0 * net_lf / cost_lf if cost_lf > 0 else 0.0,
            "expected_churn_after": float(np.mean(p_after_lf)),
            "churn_reduction_pp": 100.0 * (base_churn - float(np.mean(p_after_lf))),
        }
    )

    # 4. Vaughan Prescriptive Optimal (Unconstrained)
    mask_opt = lever_eval_df["optimal_lever"] != "NO_ACTION"
    cost_opt = float(lever_eval_df.loc[mask_opt, "optimal_cost"].sum())
    net_opt = float(lever_eval_df.loc[mask_opt, "optimal_net_gain"].sum())
    p_after_opt = float(lever_eval_df["optimal_p_after"].mean())
    policies.append(
        {
            "policy": "4. Vaughan Personalized Prescriptive (Unconstrained)",
            "customers_targeted": int(mask_opt.sum()),
            "target_rate_pct": 100.0 * float(mask_opt.mean()),
            "total_cost": cost_opt,
            "incremental_gross_clv": net_opt + cost_opt,
            "incremental_net_profit": net_opt,
            "roi_pct": 100.0 * net_opt / cost_opt if cost_opt > 0 else 0.0,
            "expected_churn_after": p_after_opt,
            "churn_reduction_pp": 100.0 * (base_churn - p_after_opt),
        }
    )

    # 5. Optional Budget-Constrained Prescriptive (Greedy ROI Ranking)
    if budget_limit is not None:
        actionable = lever_eval_df[mask_opt].sort_values("optimal_roi", ascending=False).copy()
        actionable["cum_cost"] = actionable["optimal_cost"].cumsum()
        selected_idx = actionable.index[actionable["cum_cost"] <= budget_limit]
        cost_b = float(lever_eval_df.loc[selected_idx, "optimal_cost"].sum())
        net_b = float(lever_eval_df.loc[selected_idx, "optimal_net_gain"].sum())
        p_after_b = lever_eval_df["p_churn_base"].copy()
        p_after_b.loc[selected_idx] = lever_eval_df.loc[selected_idx, "optimal_p_after"]
        policies.append(
            {
                "policy": f"5. Budget-Constrained Prescriptive (<=${budget_limit:,.0f})",
                "customers_targeted": len(selected_idx),
                "target_rate_pct": 100.0 * len(selected_idx) / n,
                "total_cost": cost_b,
                "incremental_gross_clv": net_b + cost_b,
                "incremental_net_profit": net_b,
                "roi_pct": 100.0 * net_b / cost_b if cost_b > 0 else 0.0,
                "expected_churn_after": float(p_after_b.mean()),
                "churn_reduction_pp": 100.0 * (base_churn - float(p_after_b.mean())),
            }
        )

    out = pd.DataFrame(policies)
    out["baseline_clv_total"] = base_clv
    return out


def run_sensitivity_analysis(
    df: pd.DataFrame,
    calibrated_churn_probs: np.ndarray,
    uplift_multipliers: tuple[float, ...] = (0.50, 0.75, 1.00, 1.25),
    gross_margins: tuple[float, ...] = (0.50, 0.65, 0.75),
) -> pd.DataFrame:
    """Stress-test prescriptive net profit under epistemic uncertainty in uplift & margin."""
    rows: list[dict[str, object]] = []
    for margin in gross_margins:
        econ = BusinessEconomics(gross_margin_rate=margin)
        for mult in uplift_multipliers:
            eval_df = evaluate_all_levers(
                df, calibrated_churn_probs, econ=econ, uplift_multiplier=mult
            )
            mask_opt = eval_df["optimal_lever"] != "NO_ACTION"
            total_cost = float(eval_df.loc[mask_opt, "optimal_cost"].sum())
            net_profit = float(eval_df.loc[mask_opt, "optimal_net_gain"].sum())
            rows.append(
                {
                    "gross_margin_rate": margin,
                    "uplift_multiplier": mult,
                    "targeted_customers": int(mask_opt.sum()),
                    "targeted_pct": 100.0 * float(mask_opt.mean()),
                    "total_cost": total_cost,
                    "net_profit": net_profit,
                    "roi_pct": 100.0 * net_profit / total_cost if total_cost > 0 else 0.0,
                    "churn_drop_pp": 100.0
                    * float(eval_df["p_churn_base"].mean() - eval_df["optimal_p_after"].mean()),
                }
            )
    return pd.DataFrame(rows)
