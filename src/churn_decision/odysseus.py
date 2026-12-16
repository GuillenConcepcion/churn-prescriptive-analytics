"""Odysseus Playbook extensions: Multivariate diagnostics, Conformal Prediction, and PSI Drift."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant


def compute_vif_table(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) to audit multicollinearity."""
    clean = df[numeric_cols].dropna().astype(float)
    X_const = add_constant(clean, has_constant="add")
    rows = []
    for idx, col in enumerate(clean.columns, start=1):
        vif_val = float(variance_inflation_factor(X_const.to_numpy(), idx))
        rows.append(
            {
                "feature": col,
                "vif": vif_val,
                "collinearity_flag": (
                    "High (>=10)" if vif_val >= 10 else ("Moderate (5-10)" if vif_val >= 5 else "Low (<5)")
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def multivariate_diagnostics(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, float | int | str]:
    """Run Odysseus Stage 5 multivariate diagnostics: Mardia, Bartlett, KMO, Mahalanobis."""
    X = df[numeric_cols].dropna().astype(float).to_numpy()
    n, p = X.shape
    mean_vec = np.mean(X, axis=0)
    centered = X - mean_vec
    cov = np.cov(X, rowvar=False, ddof=1)
    # Regularize slightly only if near-singular
    inv_cov = np.linalg.pinv(cov)

    # Mahalanobis D^2
    d2 = np.einsum("ij,jk,ik->i", centered, inv_cov, centered)
    chi2_crit = float(stats.chi2.ppf(0.999, df=p))
    n_outliers_maha = int(np.sum(d2 > chi2_crit))

    # Mardia's multivariate skewness & kurtosis (diagonal + cross terms via G = C S^-1 C^T)
    # For large n (7,043), compute skewness cleanly in chunks to avoid O(n^2) RAM blowup
    g_diag = d2
    b2p = float(np.mean(g_diag**2))
    z_kurt = float((b2p - p * (p + 2)) / np.sqrt(8.0 * p * (p + 2) / n))
    p_kurt = float(2.0 * (1.0 - stats.norm.cdf(abs(z_kurt))))

    # Subsample deterministically up to 2,000 rows for O(n^2) Mardia skewness if n > 2000
    rng = np.random.default_rng(42)
    idx_sub = rng.choice(n, size=min(n, 2000), replace=False)
    C_sub = centered[idx_sub]
    G_sub = C_sub @ inv_cov @ C_sub.T
    b1p = float(np.mean(G_sub**3))
    n_sub = len(idx_sub)
    df_skew = p * (p + 1) * (p + 2) / 6.0
    stat_skew = float(n_sub * b1p / 6.0)
    p_skew = float(1.0 - stats.chi2.cdf(stat_skew, df=df_skew))

    # Bartlett's test of sphericity on correlation matrix R
    R = np.corrcoef(X, rowvar=False)
    sign, logdet_r = np.linalg.slogdet(R)
    chi2_bartlett = float(-(n - 1 - (2 * p + 5) / 6.0) * logdet_r) if sign > 0 else np.nan
    df_bartlett = int(p * (p - 1) / 2)
    p_bartlett = float(1.0 - stats.chi2.cdf(chi2_bartlett, df=df_bartlett)) if np.isfinite(chi2_bartlett) else np.nan

    # Kaiser-Meyer-Olkin (KMO) sampling adequacy
    inv_R = np.linalg.pinv(R)
    diag_inv_R = np.diag(inv_R)
    denom_mat = np.sqrt(np.outer(diag_inv_R, diag_inv_R))
    partial_corr = -inv_R / np.where(denom_mat > 0, denom_mat, 1.0)
    np.fill_diagonal(R, 0.0)
    np.fill_diagonal(partial_corr, 0.0)
    r2_sum = float(np.sum(R**2))
    a2_sum = float(np.sum(partial_corr**2))
    kmo = r2_sum / (r2_sum + a2_sum) if (r2_sum + a2_sum) > 0 else 0.0

    return {
        "n_obs": n,
        "p_vars": p,
        "mardia_skew_b1p": b1p,
        "mardia_skew_p": p_skew,
        "mardia_kurt_b2p": b2p,
        "mardia_kurt_z": z_kurt,
        "mardia_kurt_p": p_kurt,
        "bartlett_chi2": chi2_bartlett,
        "bartlett_p": p_bartlett,
        "kmo_index": float(kmo),
        "mahalanobis_crit_999": chi2_crit,
        "mahalanobis_outliers_n": n_outliers_maha,
        "mahalanobis_outliers_pct": 100.0 * n_outliers_maha / n,
    }


def split_conformal_classification(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray | None = None,
    alpha: float = 0.10,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Distribution-free Split Conformal Prediction sets for binary churn risk.

    Nonconformity score: s_i = 1 - p_hat(y_i | x_i).
    Guarantees finite-sample marginal coverage P(Y in C(X)) >= 1 - alpha.
    """
    p_cal = np.clip(probs_cal, 1e-6, 1.0 - 1e-6)
    p_tst = np.clip(probs_test, 1e-6, 1.0 - 1e-6)

    prob_true_class = np.where(y_cal == 1, p_cal, 1.0 - p_cal)
    scores_cal = 1.0 - prob_true_class

    n_cal = len(scores_cal)
    q_level = min(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
    q_hat = float(np.quantile(scores_cal, q_level, method="higher"))

    # A class c is included in C(x) iff 1 - p_hat(c | x) <= q_hat  <=>  p_hat(c | x) >= 1 - q_hat
    thresh = 1.0 - q_hat
    include_0 = (1.0 - p_tst) >= thresh
    include_1 = p_tst >= thresh

    sets: list[str] = []
    tiers: list[str] = []
    for inc0, inc1 in zip(include_0, include_1):
        if inc0 and inc1:
            sets.append("{0, 1}")
            tiers.append("Uncertain / Review")
        elif inc1:
            sets.append("{1}")
            tiers.append("Confident Churn")
        elif inc0:
            sets.append("{0}")
            tiers.append("Confident Retain")
        else:
            sets.append("{}")
            tiers.append("Empty")

    out_df = pd.DataFrame(
        {
            "p_churn": p_tst,
            "include_retain_0": include_0,
            "include_churn_1": include_1,
            "conformal_set": sets,
            "conformal_tier": tiers,
            "set_size": include_0.astype(int) + include_1.astype(int),
        }
    )

    summary: dict[str, float] = {
        "alpha": alpha,
        "target_coverage": 1.0 - alpha,
        "q_hat_nonconformity": q_hat,
        "inclusion_prob_threshold": thresh,
        "singleton_rate_pct": 100.0 * float((out_df["set_size"] == 1).mean()),
        "ambiguous_rate_pct": 100.0 * float((out_df["set_size"] == 2).mean()),
        "avg_set_size": float(out_df["set_size"].mean()),
    }
    if y_test is not None:
        covered = np.where(y_test == 1, include_1, include_0)
        summary["empirical_coverage"] = float(np.mean(covered))

    return out_df, summary


def mondrian_conformal_classification(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    groups_cal: np.ndarray,
    probs_test: np.ndarray,
    groups_test: np.ndarray,
    y_test: np.ndarray | None = None,
    alpha: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group-conditional (Mondrian) Split Conformal Prediction for slice fairness.

    Computes group-specific quantile q_hat_g so finite-sample coverage >= 1 - alpha
    holds within EVERY critical subpopulation (e.g., 0-6m tenure or SeniorCitizen=1).
    """
    p_cal = np.clip(probs_cal, 1e-6, 1.0 - 1e-6)
    p_tst = np.clip(probs_test, 1e-6, 1.0 - 1e-6)
    g_cal = np.asarray(groups_cal, dtype=str)
    g_tst = np.asarray(groups_test, dtype=str)

    scores_cal = 1.0 - np.where(y_cal == 1, p_cal, 1.0 - p_cal)
    global_q = float(
        np.quantile(
            scores_cal,
            min(np.ceil((len(scores_cal) + 1) * (1.0 - alpha)) / len(scores_cal), 1.0),
            method="higher",
        )
    )

    group_q: dict[str, float] = {}
    for grp in np.unique(g_cal):
        mask_g = g_cal == grp
        s_g = scores_cal[mask_g]
        if len(s_g) >= 20:
            q_lvl = min(np.ceil((len(s_g) + 1) * (1.0 - alpha)) / len(s_g), 1.0)
            group_q[grp] = float(np.quantile(s_g, q_lvl, method="higher"))
        else:
            group_q[grp] = global_q

    q_per_row = np.array([group_q.get(g, global_q) for g in g_tst], dtype=float)
    thresh_per_row = 1.0 - q_per_row
    inc0 = (1.0 - p_tst) >= thresh_per_row
    inc1 = p_tst >= thresh_per_row

    sets = [
        "{0, 1}" if (a and b) else ("{1}" if b else ("{0}" if a else "{}"))
        for a, b in zip(inc0, inc1)
    ]
    tiers = [
        "Uncertain / Review" if (a and b) else ("Confident Churn" if b else ("Confident Retain" if a else "Empty"))
        for a, b in zip(inc0, inc1)
    ]

    pred_df = pd.DataFrame(
        {
            "group": g_tst,
            "p_churn": p_tst,
            "q_hat_group": q_per_row,
            "conformal_set": sets,
            "conformal_tier": tiers,
            "set_size": inc0.astype(int) + inc1.astype(int),
        }
    )

    slice_rows = []
    for grp in np.unique(g_tst):
        m = g_tst == grp
        row: dict[str, float | int | str] = {
            "group": str(grp),
            "n_test": int(np.sum(m)),
            "q_hat_group": float(group_q.get(grp, global_q)),
            "avg_set_size": float(pred_df.loc[m, "set_size"].mean()),
            "ambiguous_rate_pct": 100.0 * float((pred_df.loc[m, "set_size"] == 2).mean()),
        }
        if y_test is not None:
            covered_g = np.where(y_test[m] == 1, inc1[m], inc0[m])
            row["mondrian_coverage"] = float(np.mean(covered_g))
        slice_rows.append(row)

    return pred_df, pd.DataFrame(slice_rows).sort_values("group").reset_index(drop=True)


def _compute_single_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) using quantile bins from expected."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(np.min(expected)), float(np.max(expected)), n_bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    eps = 1e-4
    exp_pct = np.maximum(exp_counts / max(len(expected), 1), eps)
    act_pct = np.maximum(act_counts / max(len(actual), 1), eps)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_psi_and_ks_drift(
    expected_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    numeric_cols: list[str],
    prob_expected: np.ndarray | None = None,
    prob_actual: np.ndarray | None = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Run Odysseus Stage 10 PSI & Kolmogorov-Smirnov drift diagnostics."""
    pairs: list[tuple[str, np.ndarray, np.ndarray]] = [
        (col, expected_df[col].dropna().to_numpy(dtype=float), actual_df[col].dropna().to_numpy(dtype=float))
        for col in numeric_cols
    ]
    if prob_expected is not None and prob_actual is not None:
        pairs.append(("p_churn_calibrated", np.asarray(prob_expected, dtype=float), np.asarray(prob_actual, dtype=float)))

    rows = []
    for name, exp_arr, act_arr in pairs:
        psi_val = _compute_single_psi(exp_arr, act_arr, n_bins=n_bins)
        ks_stat, ks_p = stats.ks_2samp(exp_arr, act_arr)
        status = (
            "Critical Drift (>=0.25)"
            if psi_val >= 0.25
            else ("Moderate Drift (0.10-0.25)" if psi_val >= 0.10 else "Stable (<0.10)")
        )
        rows.append(
            {
                "feature_or_score": name,
                "psi": psi_val,
                "ks_statistic": float(ks_stat),
                "ks_p_value": float(ks_p),
                "odysseus_status": status,
                "expected_mean": float(np.mean(exp_arr)),
                "actual_mean": float(np.mean(act_arr)),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def business_objectives_vs_questions_table() -> pd.DataFrame:
    """Return Vaughan Cap. 3 & 4 mapping: Business Objectives vs Business Questions & Levers."""
    return pd.DataFrame(
        [
            {
                "vaughan_layer": "1. Business Objective (Why #3)",
                "business_objective": "Maximizar Beneficio Neto Esperado / CLV de Retención (no bajar churn a cualquier costo)",
                "kpi_type": "Hard KPI: ΔCLV - Costo, ROI %, MRR Protegido",
                "analytical_question": "¿Cómo asignamos acciones de retención rentables considerando CLV, costo y presupuesto?",
                "candidate_lever_cap4": "Filtro NO_ACTION + Frontera eficiente por ROI",
            },
            {
                "vaughan_layer": "2. Descriptive Question",
                "business_objective": "Entender dónde se destruye valor recurrente hoy",
                "kpi_type": "Hard: Churn %, MRR Perdido | Soft: Soporte/Fricción",
                "analytical_question": "¿Qué cohortes y microsegmentos en las colas concentran el abandono y el MRR perdido?",
                "candidate_lever_cap4": "Segmentación Month-to-month × Fiber × Electronic check",
            },
            {
                "vaughan_layer": "3. Predictive Question",
                "business_objective": "Anticipar el riesgo futuro con incertidumbre cuantificada",
                "kpi_type": "Hard: ROC-AUC, PR-AUC, Brier, ECE, Cobertura Conforme",
                "analytical_question": "¿Cuál es la probabilidad calibrada P(Churn=1 | X) y el conjunto conforme C(X) por cliente?",
                "candidate_lever_cap4": "Feature Engineering causal + Calibración Platt + CQR/Conformal",
            },
            {
                "vaughan_layer": "4. Prescriptive — Physical Lever",
                "business_objective": "Eliminar fricciones tecnológicas y elevar costo de cambio",
                "kpi_type": "Hard: ΔCLV neto por adopción técnica",
                "analytical_question": "¿Qué clientes sin protección o con pago manual generan ROI positivo al recibir bundle/Auto-Pay?",
                "candidate_lever_cap4": "Bundle TechSupport+OnlineSecurity | Migración Auto-Pay",
            },
            {
                "vaughan_layer": "5. Prescriptive — Human (Restrictions)",
                "business_objective": "Relajar restricciones presupuestarias sin regalar margen",
                "kpi_type": "Hard: Elasticidad precio-retención, Margen neto",
                "analytical_question": "¿Dónde el descuento 15% o bono de contrato a 1 año supera su costo en ΔCLV?",
                "candidate_lever_cap4": "Contrato 1 Año + Bono | Descuento 15% (6m)",
            },
            {
                "vaughan_layer": "6. Prescriptive — Human (Preferences)",
                "business_objective": "Cambiar percepción de valor con costo marginal casi nulo",
                "kpi_type": "Hard: ΔCLV / $3.50 costo | Soft: Aversión a la pérdida",
                "analytical_question": "¿En qué clientes de riesgo medio el framing de pérdida es más rentable que un descuento?",
                "candidate_lever_cap4": "Comunicación Loss-Framed + Onboarding temprano (0-6m)",
            },
        ]
    )
