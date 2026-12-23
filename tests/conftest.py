import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def clean_df():
    from churn.data import load_clean

    return load_clean()


@pytest.fixture(scope="session")
def small_result(clean_df):
    """A fast training run (2 models, 3 folds, small search) for tests."""
    from sklearn.ensemble import RandomForestClassifier

    from churn import modeling

    models = {
        "Logistic Regression": modeling.logistic(1.0),
        "Random Forest": RandomForestClassifier(n_estimators=60, min_samples_leaf=5, random_state=0, n_jobs=-1),
    }
    return modeling.train_and_select(clean_df, tune_iter=3, cv_splits=3, models=models)
