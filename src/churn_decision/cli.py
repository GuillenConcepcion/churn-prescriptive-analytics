"""Idempotent CLI entrypoint for headless training, MILP optimization, and Power BI export."""

from __future__ import annotations

import argparse
import json

import joblib

from .config import DATA_PROCESSED_DIR, DEFAULT_ECONOMICS, ID_COL, TARGET_COL
from .data import clean_telco_data, download_telco_dataset, load_raw_data, split_data
from .modeling import run_full_modeling_suite
from .odysseus import compute_psi_and_ks_drift, split_conformal_classification
from .optimization import solve_milp_retention_policy
from .powerbi_export import export_powerbi_star_schema
from .prescriptive import compare_retention_policies, evaluate_all_levers, run_sensitivity_analysis


def run_pipeline(budget_limit: float = 15000.0, ops_capacity: int = 450, n_iter: int = 8) -> dict:
    """Execute end-to-end zero-leakage pipeline without requiring interactive notebooks."""
    raw_path = download_telco_dataset()
    cleaned = clean_telco_data(load_raw_data(raw_path))
    splits = split_data(cleaned)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(DATA_PROCESSED_DIR / "telco_clean.csv", index=False)
    splits.train.to_csv(DATA_PROCESSED_DIR / "train.csv", index=False)
    splits.val.to_csv(DATA_PROCESSED_DIR / "val.csv", index=False)
    splits.test.to_csv(DATA_PROCESSED_DIR / "test.csv", index=False)

    suite = run_full_modeling_suite(splits.train, splits.val, splits.test, n_iter=n_iter)
    model = suite.best_calibrated_model
    joblib.dump(model, DATA_PROCESSED_DIR / "best_calibrated_model.joblib")

    drop_cols = [ID_COL, TARGET_COL]
    p_train = model.predict_proba(splits.train.drop(columns=drop_cols))[:, 1]
    p_val = model.predict_proba(splits.val.drop(columns=drop_cols))[:, 1]
    p_test = model.predict_proba(splits.test.drop(columns=drop_cols))[:, 1]

    conformal_df, conformal_summary = split_conformal_classification(
        p_val, splits.val[TARGET_COL].to_numpy(), p_test, splits.test[TARGET_COL].to_numpy(), alpha=0.10
    )
    drift_df = compute_psi_and_ks_drift(
        splits.train, splits.test, ["tenure", "MonthlyCharges", "TotalCharges"], p_train, p_test
    )
    eval_df = evaluate_all_levers(splits.test, p_test, econ=DEFAULT_ECONOMICS)
    policies_df = compare_retention_policies(eval_df, budget_limit=budget_limit)
    _, milp_summary = solve_milp_retention_policy(
        eval_df, budget_limit=budget_limit, ops_capacity_limit=ops_capacity
    )
    sens_df = run_sensitivity_analysis(splits.test, p_test)

    export_powerbi_star_schema(
        splits.test, eval_df, conformal_df, policies_df, sens_df, suite.val_comparison, drift_df
    )

    test_out = splits.test.copy()
    test_out["p_churn_calibrated"] = p_test
    test_out.to_csv(DATA_PROCESSED_DIR / "test_predictions.csv", index=False)

    return {
        "best_model": suite.best_model_name,
        "conformal_coverage": conformal_summary["empirical_coverage"],
        "max_psi": float(drift_df["psi"].max()),
        "milp_net_profit": milp_summary["incremental_net_profit"],
        "milp_roi_pct": milp_summary["roi_pct"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Odysseus Churn Prescriptive Pipeline CLI")
    parser.add_argument("--budget", type=float, default=15000.0, help="Retention budget limit (USD)")
    parser.add_argument("--ops-cap", type=int, default=450, help="Max operational interventions")
    parser.add_argument("--n-iter", type=int, default=8, help="RandomizedSearchCV iterations")
    args = parser.parse_args()

    result = run_pipeline(budget_limit=args.budget, ops_capacity=args.ops_cap, n_iter=args.n_iter)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
