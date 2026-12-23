import numpy as np
import pytest

from churn import modeling


def test_metrics_at_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = modeling.metrics_at(y, p, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["roc_auc"] == 0.75


def test_profit_threshold_prefers_contacting_when_offers_are_cheap():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.7, 0.4, 0.3, 0.2, 0.1])
    t, profit = modeling.best_profit_threshold(y, p, value_saved=1000, offer_cost=10, success_rate=0.5)
    assert 0.4 < t <= 0.7 and profit == pytest.approx(2 * 0.5 * 1000 - 2 * 10)


def test_training_beats_baseline_and_uses_holdout(small_result, clean_df):
    r = small_result
    assert r.test_metrics["roc_auc"] > 0.8  # well above random (0.5)
    assert r.test_metrics["pr_auc"] > 2 * r.baseline_test_metrics["pr_auc"]
    assert len(r.test_frame) == round(len(clean_df) * 0.2)
    assert 0 < r.threshold < 1
    assert set(r.cv_table["model"]) == {"Logistic Regression", "Random Forest"}
    # the test set keeps the overall churn rate (stratified split)
    assert r.test_frame["Churn"].mean() == pytest.approx(clean_df["Churn"].mean(), abs=0.01)


def test_probabilities_are_valid(small_result, clean_df):
    from churn.data import split_xy

    X, _ = split_xy(clean_df.head(50))
    p = small_result.pipeline.predict_proba(X)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


def test_save_and_load_roundtrip(small_result, tmp_path, clean_df):
    from churn.data import split_xy

    modeling.save(small_result, tmp_path)
    loaded = modeling.load(tmp_path)
    X, _ = split_xy(clean_df.head(20))
    np.testing.assert_allclose(loaded.pipeline.predict_proba(X), small_result.pipeline.predict_proba(X))
    assert loaded.threshold == pytest.approx(small_result.threshold)
    assert loaded.metadata["rows_test"] == len(small_result.test_frame)


def test_load_refuses_other_sklearn_version(small_result, tmp_path):
    import json

    modeling.save(small_result, tmp_path)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    meta["sklearn_version"] = "0.0"
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="Retrain"):
        modeling.load(tmp_path)
