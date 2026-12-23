import pandas as pd
import pytest

from churn.data import INPUT_COLUMNS, SchemaError, load_raw
from churn.explain import contributions, permutation_importance_table, source_of, top_reasons
from churn.predict import recommend, revenue_at_risk, risk_band, score


def test_source_of_groups_one_hot_and_aliases():
    assert source_of("Contract_Month-to-month") == "Contract"
    assert source_of("PaymentMethod_Electronic check") == "PaymentMethod"
    assert source_of("tenure_group_0-6m") == "tenure"
    assert source_of("MonthlyCharges") == "MonthlyCharges"


def test_risk_bands():
    assert risk_band(0.9, 0.45) == "High"
    assert risk_band(0.5, 0.45) == "Medium"
    assert risk_band(0.2, 0.45) == "Low"


def test_recommendations_follow_customer_profile():
    row = pd.Series(
        {
            "Contract": "Month-to-month",
            "PaymentMethod": "Electronic check",
            "InternetService": "DSL",
            "TechSupport": "Yes",
            "OnlineSecurity": "Yes",
            "MonthlyCharges": 50,
            "tenure": 30,
        }
    )
    acts = recommend(row)
    assert any("contract" in a for a in acts) and any("automatic payment" in a for a in acts)
    loyal = pd.Series(
        {
            "Contract": "Two year",
            "PaymentMethod": "Credit card (automatic)",
            "InternetService": "No",
            "MonthlyCharges": 20,
            "tenure": 60,
        }
    )
    assert recommend(loyal) == ["Keep in a regular satisfaction check-in"]


def test_score_adds_outputs_and_ranks_risky_customer_higher(small_result, clean_df):
    raw = load_raw()
    risky = raw[
        (raw["Contract"] == "Month-to-month") & (raw["tenure"] <= 2) & (raw["InternetService"] == "Fiber optic")
    ].head(1)
    safe = raw[(raw["Contract"] == "Two year") & (raw["tenure"] >= 60)].head(1)
    out = score(
        small_result.pipeline, pd.concat([risky, safe]), small_result.threshold, background=clean_df[INPUT_COLUMNS]
    )
    assert {"churn_probability", "risk_band", "predicted_churn", "recommended_actions"} <= set(out.columns)
    assert out.iloc[0]["churn_probability"] > out.iloc[1]["churn_probability"]
    assert out.iloc[1]["risk_band"] == "Low"
    assert "Contract" in out.iloc[0]["top_reasons"] or "customer" in out.iloc[0]["top_reasons"].lower()
    assert revenue_at_risk(out) > 0


def test_score_rejects_wrong_schema(small_result):
    with pytest.raises(SchemaError):
        score(small_result.pipeline, pd.DataFrame({"a": [1]}), 0.5)


def test_contributions_and_reasons(small_result, clean_df):
    X = clean_df[INPUT_COLUMNS].head(10)
    c = contributions(small_result.pipeline, X, background=clean_df[INPUT_COLUMNS])
    if c.empty:
        pytest.skip("no explainer for this model type")
    assert "Contract" in c.columns and "Contract_Month-to-month" not in c.columns
    from churn.features import ChurnFeatures

    reasons = top_reasons(c.iloc[0], ChurnFeatures().transform(X).iloc[0])
    assert 0 < len(reasons) <= 3


def test_permutation_importance_ranks_known_drivers(small_result):
    tf = small_result.test_frame
    imp = permutation_importance_table(small_result.pipeline, tf[INPUT_COLUMNS], tf["Churn"], n_repeats=2)
    top5 = set(imp.head(5)["feature"])
    assert top5 & {"tenure", "Contract", "TotalCharges", "MonthlyCharges", "InternetService"}
