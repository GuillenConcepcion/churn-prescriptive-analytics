"""Multi-family ML pipeline, CV benchmarking, tuning, calibration, and diagnostics."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import ID_COL, RANDOM_STATE, TARGET_COL
from .features import HypothesisFeatureBuilder, build_hypothesis_features
from .statistics import bootstrap_metric_ci

RAW_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
RAW_BINARY_COLS = ["SeniorCitizen", "total_charges_was_missing"]

ENGINEERED_NUMERIC_COLS = [
    "service_count",
    "protection_bundle_count",
    "streaming_bundle_count",
    "avg_charge_per_service",
    "implied_monthly_rate_diff",
    "log_total_charges",
]
ENGINEERED_BINARY_COLS = [
    "is_month_to_month",
    "is_manual_payment",
    "is_fiber_no_support",
    "is_early_tenure_high_bill",
    "has_partner_or_dependents",
]
ENGINEERED_CATEGORICAL_COLS = ["tenure_cohort"]


@dataclass
class FittedBenchmarkResult:
    """Holds benchmark metrics, fitted pipelines, and test diagnostics."""

    cv_summary: pd.DataFrame
    tuned_models: dict[str, BaseEstimator]
    val_comparison: pd.DataFrame
    best_model_name: str
    best_calibrated_model: BaseEstimator
    calibration_comparison: pd.DataFrame
    test_metrics_with_ci: pd.DataFrame
    slice_analysis: pd.DataFrame


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build leakage-free preprocessor for raw + hypothesis-engineered features."""
    num_cols = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
    bin_cols = RAW_BINARY_COLS + ENGINEERED_BINARY_COLS
    cat_cols = RAW_CATEGORICAL_COLS + ENGINEERED_CATEGORICAL_COLS

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("bin", "passthrough", bin_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(
    estimator: BaseEstimator,
    scale_numeric: bool = True,
) -> Pipeline:
    """Wrap feature engineering, preprocessing, and estimator in one Pipeline."""
    return Pipeline(
        steps=[
            ("features", HypothesisFeatureBuilder()),
            ("prep", make_preprocessor(scale_numeric=scale_numeric)),
            ("clf", estimator),
        ]
    )


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, tuple[BaseEstimator, bool]]:
    """Return diverse candidate estimators and whether numeric scaling is needed."""
    return {
        "DummyPrior": (DummyClassifier(strategy="prior"), False),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, C=1.0, random_state=random_state),
            True,
        ),
        "MLPClassifier": (
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1e-2,
                early_stopping=True,
                max_iter=400,
                random_state=random_state,
            ),
            True,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=8,
                random_state=random_state,
                n_jobs=1,
            ),
            False,
        ),
        "ExtraTrees": (
            ExtraTreesClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=8,
                random_state=random_state,
                n_jobs=1,
            ),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                random_state=random_state,
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=250,
                learning_rate=0.04,
                max_depth=4,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            ),
            False,
        ),
        "LightGBM": (
            LGBMClassifier(
                n_estimators=250,
                learning_rate=0.04,
                num_leaves=23,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                random_state=random_state,
                verbose=-1,
                n_jobs=1,
            ),
            False,
        ),
    }


def benchmark_cv_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate all candidate model families via identical StratifiedKFold CV."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "neg_brier": "neg_brier_score",
        "neg_log_loss": "neg_log_loss",
        "f1": "f1",
    }

    rows: list[dict[str, object]] = []
    for name, (est, scale) in get_candidate_models(random_state).items():
        pipe = build_model_pipeline(est, scale_numeric=scale)
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
        )
        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": float(np.mean(cv_res["test_roc_auc"])),
                "cv_roc_auc_std": float(np.std(cv_res["test_roc_auc"])),
                "train_roc_auc_mean": float(np.mean(cv_res["train_roc_auc"])),
                "overfit_gap_auc": float(
                    np.mean(cv_res["train_roc_auc"]) - np.mean(cv_res["test_roc_auc"])
                ),
                "cv_pr_auc_mean": float(np.mean(cv_res["test_pr_auc"])),
                "cv_brier_mean": float(-np.mean(cv_res["test_neg_brier"])),
                "cv_log_loss_mean": float(-np.mean(cv_res["test_neg_log_loss"])),
                "cv_f1_mean": float(np.mean(cv_res["test_f1"])),
                "mean_fit_time_s": float(np.mean(cv_res["fit_time"])),
            }
        )

    return pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)


def tune_top_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 16,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    """Hyperparameter tune key model families using StratifiedKFold on train only."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    search_specs: dict[str, tuple[BaseEstimator, bool, dict[str, list[Any]]]] = {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, random_state=random_state),
            True,
            {
                "clf__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=random_state, n_jobs=1),
            False,
            {
                "clf__n_estimators": [200, 300],
                "clf__max_depth": [6, 8, 10, 12],
                "clf__min_samples_leaf": [5, 10, 20],
                "clf__max_features": ["sqrt", 0.5],
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=random_state),
            False,
            {
                "clf__max_iter": [120, 200, 280],
                "clf__learning_rate": [0.02, 0.04, 0.06, 0.08],
                "clf__max_leaf_nodes": [15, 23, 31],
                "clf__min_samples_leaf": [20, 35, 50],
                "clf__l2_regularization": [0.1, 1.0, 5.0],
            },
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=random_state, n_jobs=1),
            False,
            {
                "clf__n_estimators": [150, 250, 350],
                "clf__learning_rate": [0.02, 0.04, 0.06],
                "clf__max_depth": [3, 4, 5],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__reg_lambda": [1.0, 3.0, 10.0],
                "clf__min_child_weight": [3, 5, 10],
            },
        ),
        "LightGBM": (
            LGBMClassifier(random_state=random_state, verbose=-1, n_jobs=1),
            False,
            {
                "clf__n_estimators": [150, 250, 350],
                "clf__learning_rate": [0.02, 0.04, 0.06],
                "clf__num_leaves": [15, 23, 31],
                "clf__min_child_samples": [20, 35, 50],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__reg_lambda": [1.0, 3.0, 10.0],
            },
        ),
    }

    tuned: dict[str, BaseEstimator] = {}
    for name, (est, scale, grid) in search_specs.items():
        pipe = build_model_pipeline(est, scale_numeric=scale)
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=grid,
            n_iter=min(n_iter, int(np.prod([len(v) for v in grid.values()]))),
            scoring="roc_auc",
            cv=cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        tuned[name] = search.best_estimator_

    return tuned


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute discrimination, calibration, and thresholded classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
        "ece": expected_calibration_error(y_true, y_prob),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def evaluate_models_on_split(
    models: dict[str, BaseEstimator],
    X_split: pd.DataFrame,
    y_split: pd.Series,
) -> pd.DataFrame:
    """Evaluate tuned models on validation/test split including latency."""
    rows: list[dict[str, object]] = []
    y_arr = y_split.to_numpy()
    for name, model in models.items():
        t0 = time.perf_counter()
        probs = model.predict_proba(X_split)[:, 1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = evaluate_binary_predictions(y_arr, probs)
        metrics["model"] = name
        metrics["inference_ms_per_1k"] = elapsed_ms * (1000.0 / max(len(X_split), 1))
        rows.append(metrics)

    return pd.DataFrame(rows).sort_values(["roc_auc", "brier_score"], ascending=[False, True]).reset_index(
        drop=True
    )


def calibrate_and_select(
    base_model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[BaseEstimator, pd.DataFrame]:
    """Compare uncalibrated vs Platt (sigmoid) vs Isotonic calibration on validation."""
    candidates: dict[str, BaseEstimator] = {"Uncalibrated": base_model}
    for method in ["sigmoid", "isotonic"]:
        cal = CalibratedClassifierCV(
            estimator=base_model,
            method=method,
            cv=5,
        )
        cal.fit(X_train, y_train)
        candidates[f"Calibrated_{method}"] = cal

    comp_df = evaluate_models_on_split(candidates, X_val, y_val)
    # Select by lowest Brier score (proper scoring rule for calibrated expected value)
    best_cal_name = str(comp_df.sort_values("brier_score", ascending=True).iloc[0]["model"])
    return candidates[best_cal_name], comp_df


def evaluate_test_with_bootstrap_ci(
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_bootstrap: int = 1000,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Evaluate final model on held-out test set with 95% bootstrap CIs and CM."""
    y_true = y_test.to_numpy()
    y_prob = model.predict_proba(X_test)[:, 1]

    metric_fns = {
        "ROC-AUC": lambda yt, ys: roc_auc_score(yt, ys),
        "PR-AUC": lambda yt, ys: average_precision_score(yt, ys),
        "Brier Score": lambda yt, ys: brier_score_loss(yt, ys),
        "Log Loss": lambda yt, ys: log_loss(yt, np.clip(ys, 1e-6, 1 - 1e-6)),
        "ECE": lambda yt, ys: expected_calibration_error(yt, ys),
        "F1 (@0.5)": lambda yt, ys: f1_score(yt, (ys >= 0.5).astype(int), zero_division=0),
    }

    rows: list[dict[str, object]] = []
    for metric_name, fn in metric_fns.items():
        pt, low, high = bootstrap_metric_ci(y_true, y_prob, fn, n_bootstrap=n_bootstrap)
        rows.append(
            {
                "metric": metric_name,
                "estimate": pt,
                "ci95_low": low,
                "ci95_high": high,
            }
        )

    cm = confusion_matrix(y_true, (y_prob >= 0.5).astype(int))
    return pd.DataFrame(rows), y_prob, cm


def slice_error_analysis(
    df_test: pd.DataFrame,
    y_prob: np.ndarray,
    slice_cols: list[str],
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Assess model calibration & discrimination across key customer slices."""
    enriched = build_hypothesis_features(df_test.copy())
    enriched["y_prob"] = y_prob

    rows: list[dict[str, object]] = []
    for col in slice_cols:
        for val, grp in enriched.groupby(col, observed=True):
            y_t = grp[target_col].to_numpy()
            y_p = grp["y_prob"].to_numpy()
            auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else np.nan
            rows.append(
                {
                    "slice_feature": col,
                    "slice_value": str(val),
                    "n": len(grp),
                    "actual_churn_rate": float(np.mean(y_t)),
                    "mean_predicted_prob": float(np.mean(y_p)),
                    "calibration_bias_pp": 100.0 * float(np.mean(y_p) - np.mean(y_t)),
                    "roc_auc": auc,
                    "brier_score": float(brier_score_loss(y_t, y_p)),
                }
            )
    return pd.DataFrame(rows)


def run_full_modeling_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_iter: int = 16,
) -> FittedBenchmarkResult:
    """Execute end-to-end leak-free benchmarking, tuning, calibration, and test audit."""
    drop_cols = [c for c in [ID_COL, TARGET_COL] if c in train_df.columns]
    X_train, y_train = train_df.drop(columns=drop_cols), train_df[TARGET_COL]
    X_val, y_val = val_df.drop(columns=drop_cols), val_df[TARGET_COL]
    X_test, y_test = test_df.drop(columns=drop_cols), test_df[TARGET_COL]

    cv_summary = benchmark_cv_models(X_train, y_train)
    tuned_models = tune_top_models(X_train, y_train, n_iter=n_iter)
    val_comparison = evaluate_models_on_split(tuned_models, X_val, y_val)

    best_model_name = str(val_comparison.iloc[0]["model"])
    best_base_model = tuned_models[best_model_name]

    best_calibrated_model, calibration_comparison = calibrate_and_select(
        best_base_model, X_train, y_train, X_val, y_val
    )

    test_metrics_with_ci, test_probs, _ = evaluate_test_with_bootstrap_ci(
        best_calibrated_model, X_test, y_test, n_bootstrap=1000
    )
    slice_analysis = slice_error_analysis(
        test_df,
        test_probs,
        slice_cols=["Contract", "InternetService", "SeniorCitizen", "tenure_cohort"],
    )

    return FittedBenchmarkResult(
        cv_summary=cv_summary,
        tuned_models=tuned_models,
        val_comparison=val_comparison,
        best_model_name=best_model_name,
        best_calibrated_model=best_calibrated_model,
        calibration_comparison=calibration_comparison,
        test_metrics_with_ci=test_metrics_with_ci,
        slice_analysis=slice_analysis,
    )
