"""Deep descriptive and inferential statistical analysis utilities."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_confint, proportion_effectsize


def wilson_ci(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    low, high = proportion_confint(successes, total, alpha=alpha, method="wilson")
    return float(low), float(high)


def descriptive_numeric_summary(
    df: pd.DataFrame,
    numeric_cols: list[str],
    group_col: str | None = None,
) -> pd.DataFrame:
    """Compute parametric & non-parametric descriptive statistics with 95% CIs."""
    groups: list[tuple[str, pd.DataFrame]]
    if group_col is None:
        groups = [("All", df)]
    else:
        groups = [("All", df)] + [
            (f"{group_col}={val}", grp) for val, grp in df.groupby(group_col, observed=True)
        ]

    rows: list[dict[str, object]] = []
    for col in numeric_cols:
        for grp_label, grp_df in groups:
            series = grp_df[col].dropna().astype(float)
            n = len(series)
            mean = float(series.mean())
            sd = float(series.std(ddof=1))
            se = sd / np.sqrt(n) if n > 0 else np.nan
            t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1)))
            ci_low = mean - t_crit * se
            ci_high = mean + t_crit * se

            q25, median, q75 = np.percentile(series, [25, 50, 75])
            iqr = float(q75 - q25)
            skew = float(stats.skew(series, bias=False))
            kurt = float(stats.kurtosis(series, fisher=True, bias=False))
            cv = sd / mean if mean != 0 else np.nan

            # D'Agostino-Pearson omnibus normality test (valid for n >= 20)
            norm_p = float(stats.normaltest(series).pvalue) if n >= 20 else np.nan

            rows.append(
                {
                    "feature": col,
                    "group": grp_label,
                    "n": n,
                    "mean": mean,
                    "sd": sd,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "median": float(median),
                    "q25": float(q25),
                    "q75": float(q75),
                    "iqr": iqr,
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "skewness": skew,
                    "excess_kurtosis": kurt,
                    "cv": cv,
                    "normality_p": norm_p,
                }
            )
    return pd.DataFrame(rows)


def descriptive_categorical_summary(
    df: pd.DataFrame,
    cat_cols: list[str],
    target_col: str = "Churn",
    revenue_col: str = "MonthlyCharges",
) -> pd.DataFrame:
    """Summarize category counts, churn rates with Wilson 95% CIs, lift, and MRR share."""
    overall_churn = float(df[target_col].mean())
    total_n = len(df)
    total_mrr = float(df[revenue_col].sum())

    rows: list[dict[str, object]] = []
    for col in cat_cols:
        grouped = df.groupby(col, observed=True)
        for cat_val, grp in grouped:
            n = len(grp)
            churn_n = int(grp[target_col].sum())
            churn_rate = churn_n / n if n > 0 else 0.0
            ci_low, ci_high = wilson_ci(churn_n, n)
            mrr = float(grp[revenue_col].sum())
            churned_mrr = float(grp.loc[grp[target_col] == 1, revenue_col].sum())
            rows.append(
                {
                    "feature": col,
                    "category": str(cat_val),
                    "n": n,
                    "share_pct": 100.0 * n / total_n,
                    "churn_count": churn_n,
                    "churn_rate": churn_rate,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "relative_risk_vs_avg": (
                        churn_rate / overall_churn if overall_churn > 0 else np.nan
                    ),
                    "mrr_total": mrr,
                    "mrr_share_pct": 100.0 * mrr / total_mrr if total_mrr > 0 else 0.0,
                    "churned_mrr": churned_mrr,
                }
            )
    return pd.DataFrame(rows)


def _cohens_d_welch(x1: np.ndarray, x0: np.ndarray) -> float:
    """Compute Cohen's d using pooled standard deviation."""
    n1, n0 = len(x1), len(x0)
    var1, var0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n0 - 1) * var0) / max(n1 + n0 - 2, 1))
    return float((np.mean(x1) - np.mean(x0)) / pooled_sd) if pooled_sd > 0 else 0.0


def inferential_numeric_tests(
    df: pd.DataFrame,
    numeric_cols: list[str],
    target_col: str = "Churn",
) -> pd.DataFrame:
    """Run parametric & non-parametric tests + effect sizes + Benjamini-Hochberg FDR."""
    rows: list[dict[str, object]] = []
    for col in numeric_cols:
        valid = df[[col, target_col]].dropna()
        x1 = valid.loc[valid[target_col] == 1, col].astype(float).to_numpy()
        x0 = valid.loc[valid[target_col] == 0, col].astype(float).to_numpy()
        y = valid[target_col].to_numpy()
        x = valid[col].astype(float).to_numpy()

        _levene_stat, levene_p = stats.levene(x1, x0)
        t_stat, t_p = stats.ttest_ind(x1, x0, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(x1, x0, alternative="two-sided")

        # Rank-biserial correlation: r = 1 - 2U / (n1 * n0)
        rank_biserial = 1.0 - (2.0 * u_stat) / (len(x1) * len(x0))
        cohens_d = _cohens_d_welch(x1, x0)
        pb_r, _pb_p = stats.pointbiserialr(y, x)
        spearman_r, spearman_p = stats.spearmanr(x, y)

        mean_diff = float(np.mean(x1) - np.mean(x0))
        se_diff = float(np.sqrt(np.var(x1, ddof=1) / len(x1) + np.var(x0, ddof=1) / len(x0)))
        # Welch-Satterthwaite degrees of freedom
        v1 = np.var(x1, ddof=1) / len(x1)
        v0 = np.var(x0, ddof=1) / len(x0)
        df_w = ((v1 + v0) ** 2) / (
            (v1**2) / max(len(x1) - 1, 1) + (v0**2) / max(len(x0) - 1, 1)
        )
        t_crit = float(stats.t.ppf(0.975, df=df_w))

        rows.append(
            {
                "feature": col,
                "mean_churn_1": float(np.mean(x1)),
                "mean_churn_0": float(np.mean(x0)),
                "mean_diff": mean_diff,
                "diff_ci95_low": mean_diff - t_crit * se_diff,
                "diff_ci95_high": mean_diff + t_crit * se_diff,
                "median_churn_1": float(np.median(x1)),
                "median_churn_0": float(np.median(x0)),
                "levene_p": float(levene_p),
                "welch_t": float(t_stat),
                "welch_p": float(t_p),
                "mann_whitney_u": float(u_stat),
                "mann_whitney_p": float(u_p),
                "cohens_d": cohens_d,
                "rank_biserial_r": float(rank_biserial),
                "point_biserial_r": float(pb_r),
                "spearman_rho": float(spearman_r),
                "spearman_p": float(spearman_p),
            }
        )

    res = pd.DataFrame(rows)
    if not res.empty:
        _, q_welch, _, _ = multipletests(res["welch_p"], method="fdr_bh")
        _, q_mw, _, _ = multipletests(res["mann_whitney_p"], method="fdr_bh")
        res["welch_q_fdr"] = q_welch
        res["mann_whitney_q_fdr"] = q_mw
        res["significant_fdr_05"] = res["mann_whitney_q_fdr"] < 0.05
    return res


def inferential_categorical_tests(
    df: pd.DataFrame,
    cat_cols: list[str],
    target_col: str = "Churn",
) -> pd.DataFrame:
    """Run Chi-square tests of independence, Cramér's V effect size, and FDR correction."""
    rows: list[dict[str, object]] = []
    for col in cat_cols:
        ct = pd.crosstab(df[col], df[target_col])
        chi2, p_val, dof, expected = stats.chi2_contingency(ct)
        n = int(ct.to_numpy().sum())
        min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
        cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else 0.0
        min_expected = float(expected.min())

        # Compute max-vs-min category churn spread to quantify business separation
        rates = df.groupby(col, observed=True)[target_col].mean()
        max_rate_cat = str(rates.idxmax())
        min_rate_cat = str(rates.idxmin())
        rate_spread_pp = 100.0 * float(rates.max() - rates.min())

        rows.append(
            {
                "feature": col,
                "levels": ct.shape[0],
                "dof": int(dof),
                "chi2": float(chi2),
                "p_value": float(p_val),
                "cramers_v": cramers_v,
                "min_expected_count": min_expected,
                "highest_risk_level": max_rate_cat,
                "lowest_risk_level": min_rate_cat,
                "churn_spread_pp": rate_spread_pp,
            }
        )

    res = pd.DataFrame(rows)
    if not res.empty:
        _, q_vals, _, _ = multipletests(res["p_value"], method="fdr_bh")
        res["q_value_fdr"] = q_vals
        res["significant_fdr_05"] = res["q_value_fdr"] < 0.05
        res = res.sort_values("cramers_v", ascending=False).reset_index(drop=True)
    return res


def compute_ab_test_sample_size(
    baseline_churn: float,
    mde_absolute_drop: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, float]:
    """Calculate required per-arm sample size for an A/B retention experiment (Cap. 4)."""
    target_churn = max(0.001, baseline_churn - mde_absolute_drop)
    es = abs(proportion_effectsize(baseline_churn, target_churn))
    analysis = NormalIndPower()
    n_per_arm = analysis.solve_power(effect_size=es, alpha=alpha, power=power, ratio=1.0)
    return {
        "baseline_churn": baseline_churn,
        "target_churn": target_churn,
        "mde_pp": 100.0 * mde_absolute_drop,
        "cohens_h": float(es),
        "alpha": alpha,
        "power": power,
        "n_per_arm": float(np.ceil(n_per_arm)),
        "total_sample_size": float(2.0 * np.ceil(n_per_arm)),
    }


def analyze_microsegments(
    df: pd.DataFrame,
    group_cols: list[str],
    target_col: str = "Churn",
    revenue_col: str = "MonthlyCharges",
    min_count: int = 30,
) -> pd.DataFrame:
    """Identify high-risk 'tail' microsegments (Vaughan Cap. 3) with Wilson CIs."""
    rows: list[dict[str, object]] = []
    total_churned_mrr = float(df.loc[df[target_col] == 1, revenue_col].sum())

    for keys, grp in df.groupby(group_cols, observed=True):
        n = len(grp)
        if n < min_count:
            continue
        churn_n = int(grp[target_col].sum())
        churn_rate = churn_n / n
        ci_low, ci_high = wilson_ci(churn_n, n)
        churned_mrr = float(grp.loc[grp[target_col] == 1, revenue_col].sum())
        row = {col: val for col, val in zip(group_cols, keys if isinstance(keys, tuple) else (keys,))}
        row.update(
            {
                "n": n,
                "churn_count": churn_n,
                "churn_rate": churn_rate,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "avg_monthly_charges": float(grp[revenue_col].mean()),
                "churned_mrr": churned_mrr,
                "share_of_total_churned_mrr_pct": (
                    100.0 * churned_mrr / total_churned_mrr if total_churned_mrr > 0 else 0.0
                ),
            }
        )
        rows.append(row)

    res = pd.DataFrame(rows)
    if not res.empty:
        res = res.sort_values(["churn_rate", "churned_mrr"], ascending=[False, False]).reset_index(
            drop=True
        )
    return res


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and stratified bootstrap (1 - alpha) CI for an ML metric."""
    rng = np.random.default_rng(random_state)
    point = float(metric_fn(y_true, y_score))
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    boot_vals: list[float] = []
    for _ in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        boot_vals.append(float(metric_fn(y_true[idx], y_score[idx])))

    low = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return point, low, high
