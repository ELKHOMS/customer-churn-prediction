import pandas as pd
import pytest

from churn.data import INPUT_COLUMNS, SchemaError, clean, load_raw, split_xy, validate
from churn.features import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, ChurnFeatures


def test_raw_dataset_shape_and_target_rate():
    raw = load_raw()
    assert raw.shape == (7043, 21)
    assert (raw["Churn"] == "Yes").mean() == pytest.approx(0.2654, abs=1e-3)


def test_clean_fixes_total_charges_and_target(clean_df):
    assert pd.api.types.is_numeric_dtype(clean_df["TotalCharges"])
    assert clean_df["TotalCharges"].isna().sum() == 0
    # the 11 blank TotalCharges belong to customers with tenure 0 -> 0.0
    assert (clean_df.loc[clean_df["tenure"] == 0, "TotalCharges"] == 0).all()
    assert set(clean_df["Churn"].unique()) == {0, 1}
    assert set(clean_df["SeniorCitizen"].unique()) == {"No", "Yes"}


def test_features_exclude_id_and_target(clean_df):
    X, y = split_xy(clean_df)
    assert "customerID" not in X.columns and "Churn" not in X.columns
    assert list(X.columns) == INPUT_COLUMNS and len(y) == len(X)


def test_engineered_features_do_not_use_target(clean_df):
    X, _ = split_xy(clean_df)
    a = ChurnFeatures().transform(X)
    b = ChurnFeatures().transform(X.assign(Churn=1 - clean_df["Churn"]))  # extra column changes nothing
    pd.testing.assert_frame_equal(
        a[ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL], b[ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL]
    )


def test_engineered_values():
    row = load_raw().iloc[[0]].copy()  # tenure 1, monthly 29.85, DSL, online backup only, e-check
    X = clean(row)[INPUT_COLUMNS]
    f = ChurnFeatures().transform(X).iloc[0]
    assert f["num_services"] == 1
    assert f["avg_monthly_spend"] == pytest.approx(29.85)
    assert f["tenure_group"] == "0-6m" and f["auto_payment"] == "No"


def test_validate_reports_problems():
    raw = load_raw().head(3)
    assert validate(raw) == []
    assert "Missing columns" in validate(raw.drop(columns=["Contract"]))[0]
    bad = raw.copy()
    bad.loc[0, "Contract"] = "Weekly"
    assert any("Contract" in p for p in validate(bad))
    bad = raw.copy()
    bad["tenure"] = bad["tenure"].astype(object)
    bad.loc[1, "tenure"] = "abc"
    with pytest.raises(SchemaError):
        clean(bad)


def test_bad_target_values_rejected():
    raw = load_raw().head(3).copy()
    raw.loc[0, "Churn"] = "Maybe"
    with pytest.raises(SchemaError, match="Churn"):
        clean(raw)
