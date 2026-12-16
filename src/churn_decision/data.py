"""Data acquisition, schema auditing, cleaning, and leakage-free splitting."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ID_COL, RANDOM_STATE, RAW_DATA_PATH, TARGET_COL, TELCO_DATA_URL

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


@dataclass(frozen=True)
class DataSplit:
    """Container for stratified train, validation, and test datasets."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def download_telco_dataset(
    url: str = TELCO_DATA_URL,
    dest_path: Path = RAW_DATA_PATH,
    force: bool = False,
) -> Path:
    """Download the public IBM Telco Customer Churn CSV if not already cached."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not force:
        return dest_path

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        content = response.read()
    dest_path.write_bytes(content)
    return dest_path


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw CSV dataset and verify expected schema."""
    df = pd.read_csv(path)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing expected columns: {missing_cols}")
    return df


def audit_data_quality(df: pd.DataFrame) -> dict[str, object]:
    """Produce a structured quality audit before any transformations."""
    n_rows, n_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df[ID_COL].duplicated().sum())

    total_charges_num = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_total_charges_mask = total_charges_num.isna()
    blank_total_charges_tenures = df.loc[blank_total_charges_mask, "tenure"].tolist()

    null_counts = df.isna().sum().to_dict()
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    blank_string_counts = {
        col: int((df[col].astype(str).str.strip() == "").sum()) for col in str_cols
    }
    churn_dist = df[TARGET_COL].value_counts(dropna=False).to_dict()

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "null_counts": null_counts,
        "blank_string_counts": blank_string_counts,
        "blank_total_charges_count": int(blank_total_charges_mask.sum()),
        "blank_total_charges_tenures": blank_total_charges_tenures,
        "negative_tenure_count": int((df["tenure"] < 0).sum()),
        "nonpositive_monthly_charges_count": int((df["MonthlyCharges"] <= 0).sum()),
        "churn_distribution": churn_dist,
    }


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco dataframe without dropping informative zero-tenure rows.

    Specifically:
    - Preserves `tenure == 0` customers whose `TotalCharges` is blank in the raw file,
      recording `total_charges_was_missing` (0/1) and imputing `TotalCharges = 0.0`.
    - Strips whitespace in string columns.
    - Maps target `Churn` ('Yes'/'No') to binary integer (1/0).
    """
    cleaned = df.copy()
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    parsed_total = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["total_charges_was_missing"] = parsed_total.isna().astype(int)
    # Customers with tenure == 0 have accrued 0 total charges so far.
    cleaned["TotalCharges"] = parsed_total.fillna(0.0).astype(float)
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].astype(float)
    cleaned["tenure"] = cleaned["tenure"].astype(int)
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(int)

    if pd.api.types.is_string_dtype(cleaned[TARGET_COL]) or cleaned[TARGET_COL].dtype == object:
        valid_targets = {"Yes", "No"}
        unexpected = set(cleaned[TARGET_COL].unique()) - valid_targets
        if unexpected:
            raise ValueError(f"Unexpected target labels: {unexpected}")
        cleaned[TARGET_COL] = cleaned[TARGET_COL].map({"No": 0, "Yes": 1}).astype(int)

    # Sanity check for impossible numeric values
    cleaned = cleaned[cleaned["tenure"] >= 0].reset_index(drop=True)
    cleaned = cleaned.replace({"": np.nan})
    return cleaned


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    val_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> DataSplit:
    """Create stratified train / validation / test splits (60% / 20% / 20% default).

    Splitting happens strictly before any feature encoding or scaling fit.
    """
    if not (0.0 < val_size < 0.5 and 0.0 < test_size < 0.5 and val_size + test_size < 0.9):
        raise ValueError("Invalid validation/test split fractions.")

    train_val, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val,
        test_size=relative_val_size,
        stratify=train_val[target_col],
        random_state=random_state,
    )
    return DataSplit(
        train=train_df.reset_index(drop=True),
        val=val_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )
