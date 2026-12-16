"""Power BI Star-Schema exporter for executive & operational BI dashboards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT
from .features import build_hypothesis_features
from .prescriptive import LEVER_CATALOG

POWERBI_DATA_DIR = PROJECT_ROOT / "data" / "powerbi"


def export_powerbi_star_schema(
    test_df: pd.DataFrame,
    lever_eval_df: pd.DataFrame,
    conformal_df: pd.DataFrame,
    policies_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    model_val_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    out_dir: Path = POWERBI_DATA_DIR,
) -> dict[str, Path]:
    """Export normalized Star-Schema CSV tables ready for Power BI Desktop."""
    out_dir.mkdir(parents=True, exist_ok=True)
    enriched = build_hypothesis_features(test_df)

    # 1. Dim_Customer
    dim_customer = enriched[
        [
            "customerID",
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "tenure",
            "tenure_cohort",
            "Contract",
            "InternetService",
            "OnlineSecurity",
            "TechSupport",
            "PaymentMethod",
            "PaperlessBilling",
            "MonthlyCharges",
            "TotalCharges",
            "service_count",
            "protection_bundle_count",
            "avg_charge_per_service",
            "is_month_to_month",
            "is_manual_payment",
            "is_fiber_no_support",
            "is_early_tenure_high_bill",
            "Churn",
        ]
    ].copy()
    dim_customer["risk_segment_label"] = np.where(
        dim_customer["is_fiber_no_support"] == 1,
        "Fiber No-Support Tail",
        np.where(dim_customer["is_month_to_month"] == 1, "Month-to-Month Core", "Contracted Base"),
    )

    # 2. Dim_Lever
    dim_lever = pd.DataFrame(
        [
            {
                "lever_id": idx + 1,
                "lever_name": lv.name,
                "lever_category": lv.lever_category,
                "mechanism": lv.mechanism,
                "relative_risk_reduction_base": lv.relative_risk_reduction_base,
                "uptake_probability": lv.uptake_probability,
                "fixed_cost": lv.fixed_cost,
                "monthly_discount_pct": lv.monthly_discount_pct,
                "monthly_flat_cost": lv.monthly_flat_cost,
                "duration_months": lv.duration_months,
            }
            for idx, lv in enumerate(LEVER_CATALOG)
        ]
    )
    lever_id_map = dict(zip(dim_lever["lever_name"], dim_lever["lever_id"]))

    # 3. Fact_Customer_Prescriptive (1 row per customer)
    top30_cutoff = float(np.quantile(lever_eval_df["p_churn_base"], 0.70))
    fact_customer = pd.DataFrame(
        {
            "customerID": lever_eval_df["customerID"],
            "actual_churn": test_df["Churn"].to_numpy(),
            "monthly_charges": lever_eval_df["MonthlyCharges"],
            "p_churn_base": lever_eval_df["p_churn_base"],
            "clv_base": lever_eval_df["clv_base"],
            "conformal_set": conformal_df["conformal_set"].to_numpy(),
            "conformal_tier": conformal_df["conformal_tier"].to_numpy(),
            "optimal_lever_id": lever_eval_df["optimal_lever"].map(lever_id_map),
            "optimal_lever_name": lever_eval_df["optimal_lever"],
            "optimal_cost": lever_eval_df["optimal_cost"],
            "optimal_net_gain": lever_eval_df["optimal_net_gain"],
            "optimal_p_after": lever_eval_df["optimal_p_after"],
            "optimal_roi": lever_eval_df["optimal_roi"],
            "naive_top30_targeted": (lever_eval_df["p_churn_base"] >= top30_cutoff).astype(int),
            "naive_top30_cost": np.where(
                (lever_eval_df["p_churn_base"] >= top30_cutoff)
                & np.isfinite(lever_eval_df["cost__HUMAN_RESTRICTION_DISCOUNT_15"]),
                lever_eval_df["cost__HUMAN_RESTRICTION_DISCOUNT_15"],
                0.0,
            ),
            "naive_top30_net_gain": np.where(
                (lever_eval_df["p_churn_base"] >= top30_cutoff)
                & np.isfinite(lever_eval_df["net_gain__HUMAN_RESTRICTION_DISCOUNT_15"]),
                lever_eval_df["net_gain__HUMAN_RESTRICTION_DISCOUNT_15"],
                0.0,
            ),
        }
    )

    # 4. Fact_Lever_Counterfactuals (long Customer x Lever grain for dynamic slicer filtering)
    cf_rows = []
    for lv in LEVER_CATALOG:
        cost_col = f"cost__{lv.name}"
        gain_col = f"net_gain__{lv.name}"
        p_col = f"p_after__{lv.name}"
        feasible = np.isfinite(lever_eval_df[cost_col])
        sub = pd.DataFrame(
            {
                "customerID": lever_eval_df.loc[feasible, "customerID"],
                "lever_id": lever_id_map[lv.name],
                "lever_name": lv.name,
                "p_churn_after": lever_eval_df.loc[feasible, p_col],
                "expected_cost": lever_eval_df.loc[feasible, cost_col],
                "expected_net_gain": lever_eval_df.loc[feasible, gain_col],
                "is_optimal_for_customer": (
                    lever_eval_df.loc[feasible, "optimal_lever"] == lv.name
                ).astype(int),
            }
        )
        cf_rows.append(sub)
    fact_counterfactuals = pd.concat(cf_rows, ignore_index=True)

    # Export all star-schema tables
    tables: dict[str, pd.DataFrame] = {
        "dim_customer.csv": dim_customer,
        "dim_lever.csv": dim_lever,
        "fact_customer_prescriptive.csv": fact_customer,
        "fact_lever_counterfactuals.csv": fact_counterfactuals,
        "fact_policy_comparison.csv": policies_df,
        "fact_sensitivity_matrix.csv": sensitivity_df,
        "fact_model_benchmark.csv": model_val_df,
        "fact_drift_psi.csv": drift_df,
    }

    paths: dict[str, Path] = {}
    for fname, df_tbl in tables.items():
        p = out_dir / fname
        df_tbl.to_csv(p, index=False)
        paths[fname] = p
    return paths
