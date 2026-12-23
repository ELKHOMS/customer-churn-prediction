"""Loading, validating and cleaning the churn data.

The default dataset is IBM's public "Telco Customer Churn" sample
(7,043 customers, 21 columns). Uploaded files must have the same input
columns; the target column ``Churn`` is optional when scoring.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telco_customer_churn.csv"
TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = ["SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
CATEGORICAL = [
    "gender",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]
INPUT_COLUMNS = [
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
]

ALLOWED_VALUES = {
    "gender": {"Male", "Female"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "PaymentMethod": {"Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"},
}


class SchemaError(ValueError):
    """The uploaded data does not have the columns or values the model needs."""


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of human-readable problems (empty if the data is usable)."""
    problems = []
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"Missing columns: {', '.join(missing)}")
        return problems
    if df.empty:
        problems.append("The file has no rows.")
    for col, allowed in ALLOWED_VALUES.items():
        bad = set(df[col].dropna().astype(str).str.strip()) - allowed
        if bad:
            problems.append(f"Unexpected values in '{col}': {', '.join(sorted(bad)[:5])}")
    for col in ("tenure", "MonthlyCharges"):
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            problems.append(f"'{col}' has {int(values.isna().sum())} non-numeric or empty values")
        elif (values < 0).any():
            problems.append(f"'{col}' has negative values")
    return problems


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types without looking at the target.

    * ``TotalCharges`` is text in the source file; 11 brand-new customers
      (tenure 0) have a blank value. A customer with no completed month has
      been billed nothing yet, so blank -> 0 when tenure is 0, otherwise
      tenure x MonthlyCharges as the best estimate.
    * ``SeniorCitizen`` 0/1 -> "No"/"Yes" so all binary columns look alike.
    * ``Churn`` Yes/No -> 1/0 when present.
    """
    problems = validate(df)
    if problems:
        raise SchemaError("; ".join(problems))
    out = df.copy()
    for c in out.select_dtypes(include=["object", "string"]).columns:
        out[c] = out[c].astype(str).str.strip()
    out["tenure"] = pd.to_numeric(out["tenure"])
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"])
    total = pd.to_numeric(out["TotalCharges"].replace("", np.nan), errors="coerce")
    estimate = np.where(out["tenure"] == 0, 0.0, out["tenure"] * out["MonthlyCharges"])
    out["TotalCharges"] = total.fillna(pd.Series(estimate, index=out.index))
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]) or set(out["SeniorCitizen"].unique()) <= {"0", "1"}:
        out["SeniorCitizen"] = (
            out["SeniorCitizen"].astype(str).map({"0": "No", "1": "Yes"}).fillna(out["SeniorCitizen"])
        )
    if TARGET in out.columns:
        out[TARGET] = out[TARGET].map({"Yes": 1, "No": 0, "1": 1, "0": 0, 1: 1, 0: 0})
        if out[TARGET].isna().any():
            raise SchemaError("'Churn' must contain only Yes/No (or 1/0).")
        out[TARGET] = out[TARGET].astype(int)
    return out


def load_clean(path: str | Path = DATA_PATH) -> pd.DataFrame:
    return clean(load_raw(path))


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target. The customer ID is dropped: it identifies a
    customer but carries no information that generalises."""
    X = df[INPUT_COLUMNS].copy()
    y = df[TARGET].copy() if TARGET in df.columns else None
    return X, y
