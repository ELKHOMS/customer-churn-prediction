"""Scoring customers, risk bands and retention recommendations."""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from .data import INPUT_COLUMNS, clean
from .explain import contributions, top_reasons
from .features import ChurnFeatures

HIGH_RISK = 0.6


def risk_band(p: float, threshold: float) -> str:
    high = max(HIGH_RISK, threshold + 0.1)
    if p >= high:
        return "High"
    if p >= threshold:
        return "Medium"
    return "Low"


def recommend(row: pd.Series) -> list[str]:
    """Retention actions that match the customer's own situation.

    These are business rules built on the churn drivers the model found
    (contract type, payment method, tenure, support services, fibre price).
    They are suggestions for a retention team, not model outputs.
    """
    actions = []
    if row.get("Contract") == "Month-to-month":
        actions.append("Offer a discount for switching to a 1- or 2-year contract")
    if row.get("PaymentMethod") == "Electronic check":
        actions.append("Encourage automatic payment (card or bank) with a small bill credit")
    if row.get("InternetService") != "No" and row.get("TechSupport") == "No":
        actions.append("Give a free 3-month tech support trial")
    if row.get("InternetService") != "No" and row.get("OnlineSecurity") == "No":
        actions.append("Bundle online security at a reduced price")
    if row.get("InternetService") == "Fiber optic" and float(row.get("MonthlyCharges", 0)) > 80:
        actions.append("Review the fibre plan price; offer a loyalty rate")
    if float(row.get("tenure", 99)) <= 6:
        actions.append("Onboarding call in the first months to solve early problems")
    if not actions:
        actions.append("Keep in a regular satisfaction check-in")
    return actions[:3]


def score(
    pipeline: Pipeline,
    raw: pd.DataFrame,
    threshold: float,
    explain: bool = True,
    background: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return the input rows with churn_probability, prediction, risk band,
    top reasons and recommended actions."""
    data = clean(raw)
    X = data[INPUT_COLUMNS]
    proba = pipeline.predict_proba(X)[:, 1]
    out = data.copy()
    out["churn_probability"] = proba.round(4)
    out["predicted_churn"] = (
        (proba >= threshold).map({True: "Yes", False: "No"})
        if hasattr(proba, "map")
        else ["Yes" if p >= threshold else "No" for p in proba]
    )
    out["risk_band"] = [risk_band(p, threshold) for p in proba]
    if explain:
        contrib = contributions(pipeline, X, background)
        if not contrib.empty:
            engineered = ChurnFeatures().transform(X)
            out["top_reasons"] = [" | ".join(top_reasons(contrib.loc[i], engineered.loc[i])) for i in X.index]
    out["recommended_actions"] = [" | ".join(recommend(r)) for _, r in data.iterrows()]
    return out


def revenue_at_risk(scored: pd.DataFrame, months: int = 12) -> float:
    """Expected monthly revenue lost over ``months`` if nobody is retained."""
    return float((scored["churn_probability"] * scored["MonthlyCharges"]).sum() * months)
