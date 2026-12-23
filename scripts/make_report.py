"""Produce reports/ (metrics, ablation, importance) and docs/images/ (charts
for the README) from the saved model.

    python -m churn train
    python scripts/make_report.py           # needs kaleido==0.2.1 for images
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from churn import modeling  # noqa: E402
from churn.data import INPUT_COLUMNS, load_clean, split_xy  # noqa: E402
from churn.explain import contributions, friendly, permutation_importance_table  # noqa: E402
from churn.features import ChurnFeatures  # noqa: E402

REPORTS, IMAGES = ROOT / "reports", ROOT / "docs" / "images"
REPORTS.mkdir(exist_ok=True)
IMAGES.mkdir(parents=True, exist_ok=True)
px.defaults.template = "plotly_white"
BLUE, ORANGE, RED, GREY = "#2563eb", "#f97316", "#ef4444", "#94a3b8"


def save_png(fig, name, w=900, h=450):
    try:
        from kaleido.scopes.plotly import PlotlyScope
    except ImportError:
        print("kaleido not installed, skipping", name)
        return
    scope = PlotlyScope(plotlyjs=os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js"))
    (IMAGES / name).write_bytes(scope.transform(fig.to_plotly_json(), format="png", width=w, height=h, scale=2))
    print("wrote", name)


df = load_clean()
m = modeling.load()
tf = m.test_frame
y, p = tf["Churn"].values, tf["churn_probability"].values

# 1. Feature-engineering ablation: same model, raw vs engineered features (5-fold CV on the training split)
X, yy = split_xy(df)
X_tr, _, y_tr, _ = train_test_split(X, yy, test_size=0.2, stratify=yy, random_state=modeling.RANDOM_STATE)
cv = StratifiedKFold(5, shuffle=True, random_state=modeling.RANDOM_STATE)
rows = []
for name, model in modeling.candidate_models(y_tr).items():
    for eng in (False, True):
        s = cross_validate(
            modeling.make_pipeline(model, engineered=eng),
            X_tr,
            y_tr,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        )
        rows.append(
            {
                "model": name,
                "features": "raw + engineered" if eng else "raw only",
                "roc_auc": s["test_roc_auc"].mean(),
                "pr_auc": s["test_pr_auc"].mean(),
            }
        )
abl = pd.DataFrame(rows)
abl.to_csv(REPORTS / "feature_ablation.csv", index=False)
print(abl.round(4).to_string(index=False))

# 2. Importance
imp = permutation_importance_table(m.pipeline, tf[INPUT_COLUMNS], tf["Churn"])
imp.to_csv(REPORTS / "permutation_importance.csv", index=False)

# 3. Metrics summary
summary = {
    "model": m.metadata["model_name"],
    "threshold": m.threshold,
    "test": m.metadata["test_metrics"],
    "test_at_0.5": m.metadata["test_metrics_at_0.5"],
    "baseline": m.metadata["baseline"],
    "best_params": m.metadata["best_params"],
}
(REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2))
m.cv_table.to_csv(REPORTS / "cv_results.csv", index=False)

# 4. Images
eng = ChurnFeatures().transform(df[INPUT_COLUMNS]).assign(Churn=df["Churn"])
r = eng.groupby("Contract")["Churn"].mean().reset_index()
fig = px.bar(r, x="Contract", y="Churn", text=r["Churn"].map("{:.0%}".format), color_discrete_sequence=[BLUE])
fig.update_layout(title="Churn rate by contract type", yaxis_tickformat=".0%", yaxis_title="Churn rate", xaxis_title="")
save_png(fig, "churn_by_contract.png", 800, 420)

roc = m.test_curves["roc"]
pr = m.test_curves["pr"]
fig = go.Figure(
    [
        go.Scatter(
            x=roc["fpr"],
            y=roc["tpr"],
            name=f"ROC (AUC {m.metadata['test_metrics']['roc_auc']:.3f})",
            line=dict(color=BLUE, width=3),
        ),
        go.Scatter(x=[0, 1], y=[0, 1], name="random", line=dict(color=GREY, dash="dot")),
    ]
)
fig.update_layout(
    title="ROC curve on the held-out test set",
    xaxis_title="False positive rate",
    yaxis_title="True positive rate",
    template="plotly_white",
    legend=dict(x=0.55, y=0.1),
)
save_png(fig, "roc_curve.png", 700, 500)
fig = go.Figure(
    [
        go.Scatter(
            x=pr["recall"],
            y=pr["precision"],
            name=f"PR (AUC {m.metadata['test_metrics']['pr_auc']:.3f})",
            line=dict(color=ORANGE, width=3),
        ),
        go.Scatter(x=[0, 1], y=[y.mean()] * 2, name="no model", line=dict(color=GREY, dash="dot")),
    ]
)
fig.update_layout(
    title="Precision-recall curve on the held-out test set",
    xaxis_title="Recall",
    yaxis_title="Precision",
    template="plotly_white",
    legend=dict(x=0.6, y=0.95),
)
save_png(fig, "pr_curve.png", 700, 500)

top = imp.head(10).sort_values("importance")
fig = px.bar(
    top,
    x="importance",
    y="label",
    orientation="h",
    error_x="std",
    color_discrete_sequence=[BLUE],
    labels={"importance": "Drop in PR-AUC when the column is shuffled", "label": ""},
)
fig.update_layout(title="Permutation importance (test set)")
save_png(fig, "importance.png", 850, 480)

c = contributions(m.pipeline, tf[INPUT_COLUMNS], background=df[INPUT_COLUMNS])
if not c.empty:
    mc = c.abs().mean().sort_values(ascending=False).head(10).rename(index=friendly).sort_values().reset_index()
    mc.columns = ["feature", "mean_abs"]
    fig = px.bar(
        mc,
        x="mean_abs",
        y="feature",
        orientation="h",
        color_discrete_sequence=[ORANGE],
        labels={"mean_abs": "Mean |SHAP value| (log-odds)", "feature": ""},
    )
    fig.update_layout(title="Average SHAP contribution per customer")
    save_png(fig, "shap_mean.png", 850, 480)

met = modeling.metrics_at(y, p, m.threshold)
cm = np.array([[met["tn"], met["fp"]], [met["fn"], met["tp"]]])
fig = px.imshow(
    cm,
    text_auto=True,
    color_continuous_scale="Blues",
    x=["Predicted stay", "Predicted churn"],
    y=["Actually stayed", "Actually churned"],
)
fig.update_layout(title=f"Confusion matrix at threshold {m.threshold:.2f}", coloraxis_showscale=False)
save_png(fig, "confusion_matrix.png", 600, 480)
print(json.dumps(summary, indent=2))
