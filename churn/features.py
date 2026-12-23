"""Feature engineering and the preprocessing pipeline.

All engineered features are computed row by row from the customer's own
inputs, never from the target or from other customers, so they cannot leak
information from the test set. Scaling and one-hot encoding are fitted
inside the sklearn Pipeline, i.e. only on the training folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import BINARY, CATEGORICAL, NUMERIC

SERVICES = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
ENGINEERED_NUMERIC = ["num_services", "avg_monthly_spend", "charge_increase_ratio", "tenure_years"]
ENGINEERED_CATEGORICAL = ["tenure_group", "auto_payment", "has_family", "protection_bundle"]


class ChurnFeatures(BaseEstimator, TransformerMixin):
    """Adds business features to the raw Telco columns.

    * num_services          - how many add-on services the customer has
    * avg_monthly_spend     - TotalCharges / tenure (what they really paid per month)
    * charge_increase_ratio - current monthly charge vs their historical average
                              (> 1 means the bill went up, a common churn trigger)
    * tenure_years, tenure_group - customer age in years / bucket
    * auto_payment          - pays by automatic bank transfer or card
    * has_family            - has a partner or dependents
    * protection_bundle     - has both online security and tech support
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["num_services"] = sum((X[s] == "Yes").astype(int) for s in SERVICES)
        X["avg_monthly_spend"] = np.where(
            X["tenure"] > 0, X["TotalCharges"] / X["tenure"].clip(lower=1), X["MonthlyCharges"]
        )
        X["charge_increase_ratio"] = (X["MonthlyCharges"] / X["avg_monthly_spend"].replace(0, np.nan)).fillna(1.0)
        X["tenure_years"] = X["tenure"] / 12
        X["tenure_group"] = pd.cut(
            X["tenure"], bins=[-1, 6, 12, 24, 48, 1000], labels=["0-6m", "7-12m", "1-2y", "2-4y", "4y+"]
        ).astype(str)
        X["auto_payment"] = X["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})
        X["has_family"] = np.where((X["Partner"] == "Yes") | (X["Dependents"] == "Yes"), "Yes", "No")
        X["protection_bundle"] = np.where((X["OnlineSecurity"] == "Yes") & (X["TechSupport"] == "Yes"), "Yes", "No")
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(input_features or []) + ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL)


def make_preprocessor(engineered: bool = True) -> ColumnTransformer:
    numeric = NUMERIC + (ENGINEERED_NUMERIC if engineered else [])
    categorical = BINARY + CATEGORICAL + (ENGINEERED_CATEGORICAL if engineered else [])
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )
