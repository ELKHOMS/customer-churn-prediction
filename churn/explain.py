"""Explaining the model: global importance and per-customer reasons.

* ``permutation_importance_table`` - model-agnostic: how much PR-AUC drops
  on the test set when one input column is shuffled.
* ``contributions`` - per-customer feature contributions with SHAP when it
  is installed (TreeExplainer for tree models, LinearExplainer for logistic
  regression). Without SHAP, logistic regression falls back to
  coefficient x standardised value, which is the exact contribution to the
  log-odds for a linear model.
* One-hot columns are grouped back to the original column, so a reason
  reads "Contract = Month-to-month", not "Contract_Month-to-month".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import BINARY, CATEGORICAL, NUMERIC
from .features import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC

try:  # optional
    import shap
except ImportError:  # pragma: no cover
    shap = None

SOURCE_COLUMNS = NUMERIC + ENGINEERED_NUMERIC + BINARY + CATEGORICAL + ENGINEERED_CATEGORICAL
FRIENDLY = {
    "tenure": "Months as a customer",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "num_services": "Number of add-on services",
    "avg_monthly_spend": "Average monthly spend",
    "charge_increase_ratio": "Current bill vs. average bill",
    "tenure_years": "Years as a customer",
    "tenure_group": "Customer age group",
    "auto_payment": "Automatic payment",
    "has_family": "Has partner/dependents",
    "protection_bundle": "Security + tech support bundle",
    "PaymentMethod": "Payment method",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "TechSupport": "Tech support",
    "PaperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "MultipleLines": "Multiple lines",
    "PhoneService": "Phone service",
}


def friendly(col: str) -> str:
    return FRIENDLY.get(col, col)


# Engineered features that are just another view of one input are reported
# under that input, so "tenure" is one reason, not three.
ALIASES = {"tenure_years": "tenure", "tenure_group": "tenure"}


def source_of(transformed_name: str) -> str:
    """Map 'Contract_Month-to-month' back to 'Contract'."""
    for col in sorted(SOURCE_COLUMNS, key=len, reverse=True):
        if transformed_name == col or transformed_name.startswith(col + "_"):
            return ALIASES.get(col, col)
    return transformed_name


def permutation_importance_table(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, n_repeats: int = 5, random_state: int = 42
) -> pd.DataFrame:
    result = permutation_importance(
        pipeline, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=random_state, n_jobs=1
    )
    table = pd.DataFrame({"feature": X.columns, "importance": result.importances_mean, "std": result.importances_std})
    table["label"] = table["feature"].map(friendly)
    return table.sort_values("importance", ascending=False, ignore_index=True)


def _transformed(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    pre = pipeline[:-1]
    Z = pre.transform(X)
    names = list(pipeline.named_steps["prep"].get_feature_names_out())
    return np.asarray(Z, dtype=float), names


def contributions(pipeline: Pipeline, X: pd.DataFrame, background: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-row contribution of each original column to the churn score.

    Positive values push towards churn. Units are log-odds (SHAP for
    logistic/XGBoost, margin for gradient boosting) or probability (random
    forest); compare them within a row, not across models.
    """
    model = pipeline.named_steps["model"]
    Z, names = _transformed(pipeline, X)
    values = None
    if shap is not None:
        try:
            if isinstance(model, LogisticRegression):
                bg = _transformed(pipeline, background)[0] if background is not None else Z
                if len(bg) > 100:
                    bg = bg[np.random.default_rng(0).choice(len(bg), 100, replace=False)]
                explainer = shap.LinearExplainer(model, bg)
                values = explainer.shap_values(Z)
            else:
                explainer = shap.TreeExplainer(model)
                values = explainer.shap_values(Z, check_additivity=False)
            if isinstance(values, list):
                values = values[1]
            values = np.asarray(values)
            if values.ndim == 3:
                values = values[:, :, 1]
        except Exception:
            values = None
    if values is None and isinstance(model, LogisticRegression):
        bg = _transformed(pipeline, background)[0] if background is not None else Z
        values = (Z - bg.mean(axis=0)) * model.coef_[0]
    if values is None:
        return pd.DataFrame(index=X.index)
    frame = pd.DataFrame(values, columns=names, index=X.index)
    return frame.T.groupby([source_of(n) for n in names]).sum().T


def top_reasons(contrib_row: pd.Series, raw_row: pd.Series, k: int = 3) -> list[str]:
    """The k strongest reasons pushing this customer towards churn, in words."""
    reasons = []
    for col, val in contrib_row.sort_values(ascending=False).items():
        if val <= 0 or len(reasons) >= k:
            break
        value = raw_row.get(col)
        if col == "tenure":
            text = f"New customer ({int(value)} months)" if value <= 12 else f"Tenure {int(value)} months"
        elif col in ("MonthlyCharges", "TotalCharges", "avg_monthly_spend"):
            text = f"{friendly(col)} {value:,.2f}"
        elif col == "charge_increase_ratio":
            text = f"Bill is {value:.0%} of their usual average"
        elif col == "num_services":
            text = f"Only {int(value)} add-on services"
        elif value is None or (isinstance(value, float) and np.isnan(value)):
            text = friendly(col)
        else:
            text = f"{friendly(col)}: {value}"
        reasons.append(text)
    return reasons
