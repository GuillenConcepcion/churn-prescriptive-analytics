"""Exact MILP multi-constraint retention optimization and OAT Tornado sensitivity analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .config import DEFAULT_ECONOMICS, BusinessEconomics
from .prescriptive import LEVER_CATALOG, evaluate_all_levers

OPS_INTENSIVE_LEVERS = {
    "PHYSICAL_BUNDLE_SECURITY_SUPPORT",
    "PHYSICAL_TECH_AUTOPAY_MIGRATION",
    "HUMAN_RESTRICTION_CONTRACT_LOCK",
}


def solve_milp_retention_policy(
    lever_eval_df: pd.DataFrame,
    budget_limit: float,
    ops_capacity_limit: int | None = None,
    max_churn_ceiling: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Solve exact Mixed-Integer Linear Program (MILP) for personalized retention.

    Maximizes sum_{i, a} ENG_{i,a} * z_{i,a} subject to:
      1. Exactly one lever per customer (including NO_ACTION): sum_a z_{i,a} = 1
      2. Total Budget: sum_{i,a} Cost_{i,a} * z_{i,a} <= budget_limit
      3. Operational Capacity (optional): sum_{i, a in OPS} z_{i,a} <= ops_capacity_limit
      4. Portfolio Churn Ceiling (optional): (1/N) sum_{i,a} p_{i,a} * z_{i,a} <= max_churn_ceiling
    """
    n = len(lever_eval_df)
    lever_names = [lv.name for lv in LEVER_CATALOG]

    # Flatten feasible (i, a) decision variables
    var_cust: list[int] = []
    var_lever: list[int] = []
    c_obj: list[float] = []  # minimize -net_gain
    costs: list[float] = []
    p_afters: list[float] = []
    is_ops: list[float] = []

    for a_idx, lv_name in enumerate(lever_names):
        gain_arr = lever_eval_df[f"net_gain__{lv_name}"].to_numpy(dtype=float)
        cost_arr = lever_eval_df[f"cost__{lv_name}"].to_numpy(dtype=float)
        p_arr = lever_eval_df[f"p_after__{lv_name}"].to_numpy(dtype=float)
        feasible_idx = np.where(np.isfinite(gain_arr) & np.isfinite(cost_arr))[0]

        ops_flag = 1.0 if lv_name in OPS_INTENSIVE_LEVERS else 0.0
        for i in feasible_idx:
            var_cust.append(int(i))
            var_lever.append(a_idx)
            c_obj.append(-float(gain_arr[i]))
            costs.append(float(cost_arr[i]))
            p_afters.append(float(p_arr[i]))
            is_ops.append(ops_flag)

    n_vars = len(c_obj)
    col_indices = np.arange(n_vars)

    # Constraint 1: One lever per customer (N equality rows)
    row_idx = list(var_cust)
    col_idx = list(col_indices)
    data_vals = [1.0] * n_vars
    lb = [1.0] * n
    ub = [1.0] * n
    next_row = n

    # Constraint 2: Budget <= budget_limit
    row_idx.extend([next_row] * n_vars)
    col_idx.extend(col_indices.tolist())
    data_vals.extend(costs)
    lb.append(-np.inf)
    ub.append(float(budget_limit))
    next_row += 1

    # Constraint 3: Operational capacity <= ops_capacity_limit
    if ops_capacity_limit is not None:
        row_idx.extend([next_row] * n_vars)
        col_idx.extend(col_indices.tolist())
        data_vals.extend(is_ops)
        lb.append(-np.inf)
        ub.append(float(ops_capacity_limit))
        next_row += 1

    # Constraint 4: Portfolio churn ceiling <= max_churn_ceiling
    if max_churn_ceiling is not None:
        row_idx.extend([next_row] * n_vars)
        col_idx.extend(col_indices.tolist())
        data_vals.extend([p / n for p in p_afters])
        lb.append(-np.inf)
        ub.append(float(max_churn_ceiling))
        next_row += 1

    A_mat = csc_matrix((data_vals, (row_idx, col_idx)), shape=(next_row, n_vars))
    constraints = LinearConstraint(A_mat, lb=lb, ub=ub)

    res = milp(
        c=np.asarray(c_obj, dtype=float),
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
    )
    if not res.success:
        raise RuntimeError(f"MILP optimization failed: {res.message}")

    chosen_mask = res.x > 0.5
    assigned_lever = np.empty(n, dtype=object)
    assigned_cost = np.zeros(n, dtype=float)
    assigned_gain = np.zeros(n, dtype=float)
    assigned_p = np.zeros(n, dtype=float)

    for v_i in np.where(chosen_mask)[0]:
        c_i = var_cust[v_i]
        assigned_lever[c_i] = lever_names[var_lever[v_i]]
        assigned_cost[c_i] = costs[v_i]
        assigned_gain[c_i] = -c_obj[v_i]
        assigned_p[c_i] = p_afters[v_i]

    out_df = pd.DataFrame(
        {
            "customerID": lever_eval_df["customerID"],
            "milp_lever": assigned_lever,
            "milp_cost": assigned_cost,
            "milp_net_gain": assigned_gain,
            "milp_p_after": assigned_p,
        }
    )

    total_cost = float(np.sum(assigned_cost))
    total_gain = float(np.sum(assigned_gain))
    base_churn = float(lever_eval_df["p_churn_base"].mean())
    ops_used = int(np.sum(np.isin(assigned_lever, list(OPS_INTENSIVE_LEVERS))))

    summary = {
        "status": str(res.message),
        "budget_limit": float(budget_limit),
        "ops_capacity_limit": int(ops_capacity_limit) if ops_capacity_limit is not None else -1,
        "customers_targeted": int(np.sum(assigned_lever != "NO_ACTION")),
        "ops_intensive_used": ops_used,
        "total_cost": total_cost,
        "incremental_net_profit": total_gain,
        "roi_pct": 100.0 * total_gain / total_cost if total_cost > 0 else 0.0,
        "expected_churn_after": float(np.mean(assigned_p)),
        "churn_reduction_pp": 100.0 * (base_churn - float(np.mean(assigned_p))),
    }
    return out_df, summary


def run_tornado_sensitivity_analysis(
    df: pd.DataFrame,
    calibrated_probs: np.ndarray,
    base_budget: float = 15000.0,
    base_ops_cap: int = 450,
) -> pd.DataFrame:
    """Run One-at-a-Time (OAT) Tornado sensitivity analysis on MILP Net Profit."""

    def _eval_profit(
        gross_margin: float = DEFAULT_ECONOMICS.gross_margin_rate,
        discount_rate: float = DEFAULT_ECONOMICS.monthly_discount_rate,
        horizon: int = DEFAULT_ECONOMICS.clv_horizon_months,
        uplift_mult: float = 1.0,
        budget: float = base_budget,
        ops_cap: int = base_ops_cap,
    ) -> float:
        econ = BusinessEconomics(
            gross_margin_rate=gross_margin,
            monthly_discount_rate=discount_rate,
            clv_horizon_months=horizon,
        )
        ev = evaluate_all_levers(df, calibrated_probs, econ=econ, uplift_multiplier=uplift_mult)
        _, summ = solve_milp_retention_policy(ev, budget_limit=budget, ops_capacity_limit=ops_cap)
        return float(summ["incremental_net_profit"])

    base_profit = _eval_profit()

    scenarios = [
        ("Uplift Causal Multiplier (0.60x - 1.40x)", {"uplift_mult": 0.60}, {"uplift_mult": 1.40}),
        ("Gross Margin Rate (50% - 80%)", {"gross_margin": 0.50}, {"gross_margin": 0.80}),
        ("CLV Horizon Months (12m - 36m)", {"horizon": 12}, {"horizon": 36}),
        ("Ops Capacity Limit (200 - 700)", {"ops_cap": 200}, {"ops_cap": 700}),
        ("Budget Limit ($7.5k - $22.5k)", {"budget": 7500.0}, {"budget": 22500.0}),
        ("Monthly Discount Rate (2.0% - 0.5%)", {"discount_rate": 0.020}, {"discount_rate": 0.005}),
    ]

    rows = []
    for label, low_kw, high_kw in scenarios:
        p_low = _eval_profit(**low_kw)
        p_high = _eval_profit(**high_kw)
        rows.append(
            {
                "parameter": label,
                "base_net_profit": base_profit,
                "low_net_profit": p_low,
                "high_net_profit": p_high,
                "delta_low": p_low - base_profit,
                "delta_high": p_high - base_profit,
                "swing_usd": abs(p_high - p_low),
            }
        )
    return pd.DataFrame(rows).sort_values("swing_usd", ascending=False).reset_index(drop=True)
