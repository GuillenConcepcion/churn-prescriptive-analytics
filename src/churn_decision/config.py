"""Project configuration, paths, and explicit business-economics assumptions."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TELCO_DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_DATA_PATH = DATA_RAW_DIR / "telco_customer_churn.csv"

RANDOM_STATE = 42
TARGET_COL = "Churn"
ID_COL = "customerID"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_FLAG_COLS = ["SeniorCitizen", "total_charges_was_missing"]


@dataclass(frozen=True)
class BusinessEconomics:
    """Explicit unit-economics assumptions for CLV & prescriptive lever evaluation.

    These parameters bridge predictive probabilities P(churn | x) to expected
    financial value (Vaughan, Chapters 3 & 4):
    - Maximize expected net profit / CLV rather than blindly minimizing churn rate.
    """

    gross_margin_rate: float = 0.65
    monthly_discount_rate: float = 0.01  # ~12.68% annualized WACC
    clv_horizon_months: int = 24
    customer_acquisition_cost: float = 320.0
    baseline_retention_admin_cost: float = 4.0


DEFAULT_ECONOMICS = BusinessEconomics()
