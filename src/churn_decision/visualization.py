"""Publication-grade Matplotlib / Seaborn visualization helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .config import REPORTS_FIGURES_DIR

PALETTE = {
    "retained": "#1F4E79",
    "churned": "#C0392B",
    "accent": "#2E86AB",
    "positive": "#1E8449",
    "warning": "#D68910",
    "neutral": "#5D6D7E",
}


def set_publication_style() -> None:
    """Apply clean editorial theme for portfolio charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        }
    )


def save_figure(fig: plt.Figure, filename: str, out_dir: Path = REPORTS_FIGURES_DIR) -> Path:
    """Save figure safely with tight bounding box."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, bbox_inches="tight")
    return path


def plot_numeric_distributions(
    df: pd.DataFrame,
    numeric_cols: list[str],
    target_col: str = "Churn",
) -> plt.Figure:
    """Plot KDE/histogram and boxplots stratified by Churn."""
    set_publication_style()
    n_cols = len(numeric_cols)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.2 * n_cols, 8.2))
    labels = {0: "Retained (0)", 1: "Churned (1)"}
    colors = {0: PALETTE["retained"], 1: PALETTE["churned"]}

    for idx, col in enumerate(numeric_cols):
        ax_top = axes[0, idx]
        for grp_val in [0, 1]:
            subset = df.loc[df[target_col] == grp_val, col]
            sns.kdeplot(
                subset,
                ax=ax_top,
                fill=True,
                alpha=0.30,
                linewidth=2,
                color=colors[grp_val],
                label=labels[grp_val],
            )
            ax_top.axvline(subset.median(), color=colors[grp_val], linestyle="--", linewidth=1.2)
        ax_top.set_title(f"Distribution: {col}")
        ax_top.set_xlabel(col)
        ax_top.legend()

        ax_bot = axes[1, idx]
        plot_df = df[[col, target_col]].copy()
        plot_df["Status"] = plot_df[target_col].map(labels)
        sns.boxplot(
            data=plot_df,
            x="Status",
            y=col,
            hue="Status",
            palette={labels[0]: colors[0], labels[1]: colors[1]},
            legend=False,
            ax=ax_bot,
            width=0.5,
        )
        ax_bot.set_title(f"Spread & Outliers: {col}")
        ax_bot.set_xlabel("")

    fig.suptitle("Descriptive Profiling: Numerical Features by Churn Status (dashed = median)", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_categorical_churn_rates_with_ci(
    cat_summary: pd.DataFrame,
    features: list[str],
    overall_churn: float,
) -> plt.Figure:
    """Plot churn rates with 95% Wilson CIs across key categorical drivers."""
    set_publication_style()
    n_feats = len(features)
    n_rows = int(np.ceil(n_feats / 2))
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.5, 4.3 * n_rows))
    axes_flat = np.ravel(axes)

    for idx, feat in enumerate(features):
        ax = axes_flat[idx]
        sub = cat_summary[cat_summary["feature"] == feat].sort_values("churn_rate", ascending=True)
        y_pos = np.arange(len(sub))
        rates = sub["churn_rate"].to_numpy() * 100.0
        err_low = (sub["churn_rate"] - sub["ci95_low"]).to_numpy() * 100.0
        err_high = (sub["ci95_high"] - sub["churn_rate"]).to_numpy() * 100.0

        bar_colors = [
            PALETTE["churned"] if r > overall_churn * 100.0 else PALETTE["retained"]
            for r in rates
        ]
        ax.barh(y_pos, rates, xerr=[err_low, err_high], color=bar_colors, alpha=0.88, capsize=4)
        ax.axvline(overall_churn * 100.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.3, label=f"Avg ({overall_churn*100:.1f}%)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["category"])
        ax.set_xlabel("Churn Rate (%) ± 95% Wilson CI")
        ax.set_title(f"Churn Rate by {feat}")
        ax.set_xlim(0, max(65.0, float(np.max(rates + err_high)) + 8.0))
        for y_i, (r, n_val) in enumerate(zip(rates, sub["n"])):
            ax.text(r + 1.5, y_i, f"{r:.1f}% (n={n_val:,})", va="center", fontsize=9)
        ax.legend(loc="lower right")

    for j in range(n_feats, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Inferential Risk Profiling: Churn Rates with 95% Wilson Confidence Intervals", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_model_diagnostics(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    best_model_name: str,
    cm: np.ndarray,
) -> plt.Figure:
    """Plot ROC, Precision-Recall, Reliability Calibration, and Confusion Matrix."""
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))

    # 1. ROC Curves
    ax = axes[0, 0]
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        lw = 2.5 if name == best_model_name else 1.4
        alpha = 1.0 if name == best_model_name else 0.75
        ax.plot(fpr, tpr, linewidth=lw, alpha=alpha, label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_title("ROC Curves (Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8.5, loc="lower right")

    # 2. Precision-Recall Curves
    ax = axes[0, 1]
    baseline_prevalence = float(np.mean(y_true))
    for name, probs in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        lw = 2.5 if name == best_model_name else 1.4
        alpha = 1.0 if name == best_model_name else 0.75
        ax.plot(rec, prec, linewidth=lw, alpha=alpha, label=name)
    ax.axhline(baseline_prevalence, color="black", linestyle="--", alpha=0.5, label=f"No-Skill ({baseline_prevalence:.2f})")
    ax.set_title("Precision-Recall Curves (Test Set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8.5, loc="upper right")

    # 3. Calibration Curve
    ax = axes[1, 0]
    for name, probs in model_probs.items():
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        lw = 2.5 if name == best_model_name else 1.3
        marker = "o" if name == best_model_name else ""
        ax.plot(mean_pred, frac_pos, marker=marker, linewidth=lw, label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    ax.set_title("Probability Calibration (Decile Reliability)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.legend(fontsize=8.5, loc="upper left")

    # 4. Confusion Matrix for Best Calibrated Model
    ax = axes[1, 1]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained (0)", "Churned (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.grid(False)
    ax.set_title(f"Confusion Matrix (@0.50): {best_model_name}")

    fig.suptitle("Predictive Model Benchmarking & Calibration Diagnostics", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig
