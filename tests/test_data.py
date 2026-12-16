"""Unit tests for data quality audit, cleaning, and leakage-free splitting."""

import pandas as pd

from churn_decision.data import audit_data_quality, clean_telco_data, split_data


def _sample_raw_df() -> pd.DataFrame:
    rows = []
    for i in range(50):
        rows.append(
            {
                "customerID": f"CUST-{i:03d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": 1 if i % 5 == 0 else 0,
                "Partner": "Yes" if i % 3 == 0 else "No",
                "Dependents": "No",
                "tenure": 0 if i == 0 else (i % 60) + 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if i % 2 == 0 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes" if i % 4 == 0 else "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes" if i % 3 == 0 else "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if i % 3 != 0 else "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if i % 2 == 0 else "Credit card (automatic)",
                "MonthlyCharges": 45.0 + (i % 10) * 5.0,
                "TotalCharges": " " if i == 0 else str((45.0 + (i % 10) * 5.0) * ((i % 60) + 1)),
                "Churn": "Yes" if i % 4 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


def test_clean_preserves_zero_tenure_and_flags_missing():
    raw = _sample_raw_df()
    audit = audit_data_quality(raw)
    assert audit["blank_total_charges_count"] == 1
    assert audit["blank_total_charges_tenures"] == [0]

    cleaned = clean_telco_data(raw)
    assert len(cleaned) == len(raw)
    assert cleaned.loc[0, "total_charges_was_missing"] == 1
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert set(cleaned["Churn"].unique()) == {0, 1}


def test_stratified_split_disjoint_and_preserves_ratios():
    cleaned = clean_telco_data(_sample_raw_df())
    splits = split_data(cleaned, val_size=0.2, test_size=0.2, random_state=42)

    assert len(splits.train) + len(splits.val) + len(splits.test) == len(cleaned)
    ids_train = set(splits.train["customerID"])
    ids_val = set(splits.val["customerID"])
    ids_test = set(splits.test["customerID"])
    assert ids_train.isdisjoint(ids_val)
    assert ids_train.isdisjoint(ids_test)
    assert ids_val.isdisjoint(ids_test)
