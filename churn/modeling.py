"""Model training, evaluation, threshold choice and persistence.

Workflow (see ``train_and_select``):

1. Stratified 80/20 split **before** anything is fitted. The test set is
   only used once, at the end, to report final numbers.
2. Each candidate model is a Pipeline(features -> preprocessing -> model),
   so scaling and encoding are learned inside each CV fold only.
3. 5-fold stratified cross-validation on the training set compares models
   on ROC-AUC, PR-AUC, precision, recall and F1.
4. The best model by CV PR-AUC (the better metric when the positive class
   is the minority) gets a randomized hyperparameter search.
5. The decision threshold is chosen on out-of-fold training predictions,
   not on the test set.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .features import ChurnFeatures, make_preprocessor

try:  # optional
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

RANDOM_STATE = 42
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}


# scikit-learn 1.10 renamed LogisticRegression's C (inverse strength) to alpha = 1 / C.
_LR_USES_ALPHA = "alpha" in LogisticRegression().get_params()


def logistic(c: float = 1.0) -> LogisticRegression:
    strength = {"alpha": 1.0 / c} if _LR_USES_ALPHA else {"C": c}
    return LogisticRegression(max_iter=2000, class_weight="balanced", **strength)


def n_jobs() -> int:
    """Worker count that respects container CPU limits.

    ``n_jobs=-1`` uses the host's CPU count, which inside a container with a CPU quota
    (Streamlit Community Cloud, Docker) starts far more threads than the CPUs actually
    available and makes training crawl. Override with ``CHURN_N_JOBS``.
    """
    if os.environ.get("CHURN_N_JOBS"):
        return max(1, int(os.environ["CHURN_N_JOBS"]))
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:  # cgroup v2 quota, e.g. "100000 100000" = 1 CPU
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            cpus = min(cpus, max(1, int(int(quota) // int(period))))
    except (OSError, ValueError):
        pass
    return max(1, min(cpus, 4))


def candidate_models(y_train: pd.Series | None = None) -> dict[str, object]:
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1)) if y_train is not None else 2.8
    models = {
        "Logistic Regression": logistic(1.0),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=n_jobs(),
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, class_weight="balanced", random_state=RANDOM_STATE
        ),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs(),
        )
    return models


SEARCH_SPACES = {
    "Logistic Regression": (
        {"model__alpha": 1.0 / np.logspace(-2, 1.5, 20)} if _LR_USES_ALPHA else {"model__C": np.logspace(-2, 1.5, 20)}
    ),
    "Random Forest": {
        "model__n_estimators": [300, 500, 700],
        "model__max_depth": [None, 6, 10, 16],
        "model__min_samples_leaf": [2, 5, 10, 20],
        "model__max_features": ["sqrt", 0.3, 0.5],
    },
    "Gradient Boosting": {
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__max_iter": [200, 300, 500],
        "model__max_leaf_nodes": [7, 15, 31],
        "model__l2_regularization": [0.0, 0.1, 1.0],
        "model__min_samples_leaf": [10, 20, 40],
    },
    "XGBoost": {
        "model__n_estimators": [200, 400, 700],
        "model__learning_rate": [0.01, 0.03, 0.06],
        "model__max_depth": [3, 4, 5, 6],
        "model__subsample": [0.7, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5],
    },
}


def make_pipeline(model, engineered: bool = True) -> Pipeline:
    steps = [("features", ChurnFeatures())] if engineered else []
    steps += [("prep", make_preprocessor(engineered)), ("model", model)]
    return Pipeline(steps)


# ---------------------------------------------------------------- metrics
def metrics_at(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def best_f1_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def best_profit_threshold(
    y_true, proba, value_saved: float, offer_cost: float, success_rate: float
) -> tuple[float, float]:
    """Threshold that maximises expected retention profit.

    For each customer we contact: we pay ``offer_cost``; if they would have
    churned, the offer keeps them with probability ``success_rate`` and we
    save ``value_saved``. Returns (threshold, profit at that threshold).
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    best = (0.5, -np.inf)
    for t in np.linspace(0.05, 0.95, 91):
        contact = proba >= t
        tp = (contact & (y_true == 1)).sum()
        profit = tp * success_rate * value_saved - contact.sum() * offer_cost
        if profit > best[1]:
            best = (float(t), float(profit))
    return best


def curves(y_true, proba) -> dict:
    fpr, tpr, _ = roc_curve(y_true, proba)
    prec, rec, _ = precision_recall_curve(y_true, proba)
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": prec.tolist(), "recall": rec.tolist()},
    }


# --------------------------------------------------------------- training
@dataclass
class TrainingResult:
    best_name: str
    pipeline: Pipeline
    threshold: float
    cv_table: pd.DataFrame
    test_metrics: dict
    test_metrics_default: dict
    baseline_test_metrics: dict
    best_params: dict
    test_curves: dict
    test_frame: pd.DataFrame  # X_test with y and probability, for the dashboard
    metadata: dict = field(default_factory=dict)


def compare_models(X, y, models: dict | None = None, cv_splits: int = 5) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in (models or candidate_models(y)).items():
        t0 = time.perf_counter()
        scores = cross_validate(make_pipeline(model), X, y, cv=cv, scoring=SCORING, n_jobs=1)
        row = {"model": name}
        for key in SCORING:
            row[key] = float(np.mean(scores[f"test_{key}"]))
            row[f"{key}_std"] = float(np.std(scores[f"test_{key}"]))
        row["fit_seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False, ignore_index=True)


def train_and_select(
    df: pd.DataFrame, target: str = "Churn", tune_iter: int = 20, cv_splits: int = 5, models: dict | None = None
) -> TrainingResult:
    # OpenMP/BLAS pools (Gradient Boosting, XGBoost, numpy) also default to the host's CPU count.
    with threadpool_limits(limits=n_jobs()):
        return _train_and_select(df, target, tune_iter, cv_splits, models)


def _train_and_select(
    df: pd.DataFrame, target: str, tune_iter: int, cv_splits: int, models: dict | None
) -> TrainingResult:
    from .data import split_xy

    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    models = models or candidate_models(y_train)
    cv_table = compare_models(X_train, y_train, models, cv_splits)
    best_name = cv_table.iloc[0]["model"]
    pipe = make_pipeline(clone(models[best_name]))

    best_params = {}
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    space = SEARCH_SPACES.get(best_name)
    if space and tune_iter > 0:
        search = RandomizedSearchCV(
            pipe, space, n_iter=tune_iter, scoring="average_precision", cv=cv, random_state=RANDOM_STATE, n_jobs=1
        )
        search.fit(X_train, y_train)
        tuned_score = search.best_score_
        if tuned_score >= cv_table.iloc[0]["pr_auc"]:
            pipe = search.best_estimator_
            best_params = {
                k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                for k, v in search.best_params_.items()
            }
        else:
            pipe.fit(X_train, y_train)
    else:
        pipe.fit(X_train, y_train)

    # Threshold from out-of-fold predictions on the TRAINING set only.
    oof = cross_val_predict(clone(pipe), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, oof)

    proba = pipe.predict_proba(X_test)[:, 1]
    test_metrics = metrics_at(y_test, proba, threshold)
    test_default = metrics_at(y_test, proba, 0.5)

    # Baseline: always predict the training churn rate -> ROC-AUC 0.5, PR-AUC = churn rate.
    base = np.full(len(y_test), y_train.mean())
    baseline = {
        "roc_auc": 0.5,
        "pr_auc": float(average_precision_score(y_test, base)),
        "churn_rate_test": float(y_test.mean()),
    }

    test_frame = X_test.copy()
    test_frame["Churn"] = y_test.values
    test_frame["churn_probability"] = proba

    meta = {
        "model_name": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "churn_rate_train": float(y_train.mean()),
        "threshold": threshold,
        "threshold_rule": "maximises F1 on out-of-fold training predictions",
        "best_params": best_params,
        "cv_folds": cv_splits,
        "random_state": RANDOM_STATE,
    }
    return TrainingResult(
        best_name,
        pipe,
        threshold,
        cv_table,
        test_metrics,
        test_default,
        baseline,
        best_params,
        curves(y_test, proba),
        test_frame,
        meta,
    )


# ------------------------------------------------------------ persistence
def save(result: TrainingResult, directory: str | Path = MODELS_DIR) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.pipeline, directory / "churn_model.joblib")
    meta = dict(result.metadata)
    meta["test_metrics"] = result.test_metrics
    meta["test_metrics_at_0.5"] = result.test_metrics_default
    meta["baseline"] = result.baseline_test_metrics
    (directory / "metadata.json").write_text(json.dumps(meta, indent=2))
    result.cv_table.to_csv(directory / "cv_results.csv", index=False)
    result.test_frame.to_csv(directory / "test_predictions.csv", index=False)
    (directory / "test_curves.json").write_text(json.dumps(result.test_curves))
    return directory


@dataclass
class LoadedModel:
    pipeline: Pipeline
    metadata: dict
    cv_table: pd.DataFrame
    test_frame: pd.DataFrame
    test_curves: dict

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])


def load(directory: str | Path = MODELS_DIR) -> LoadedModel:
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text())
    if meta.get("sklearn_version") != sklearn.__version__:
        raise RuntimeError(
            f"Model was trained with scikit-learn {meta.get('sklearn_version')}, "
            f"but {sklearn.__version__} is installed. Retrain with `python -m churn train`."
        )
    return LoadedModel(
        joblib.load(directory / "churn_model.joblib"),
        meta,
        pd.read_csv(directory / "cv_results.csv"),
        pd.read_csv(directory / "test_predictions.csv"),
        json.loads((directory / "test_curves.json").read_text()),
    )


def model_exists(directory: str | Path = MODELS_DIR) -> bool:
    directory = Path(directory)
    return (directory / "churn_model.joblib").exists() and (directory / "metadata.json").exists()


def metadata_summary(result: TrainingResult) -> dict:
    return {**asdict(result)["metadata"], "test_metrics": result.test_metrics}
