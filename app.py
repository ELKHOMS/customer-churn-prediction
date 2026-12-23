"""Streamlit dashboard for the churn model.

Run:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from churn import modeling
from churn.data import INPUT_COLUMNS, SchemaError, load_clean, load_raw
from churn.explain import contributions, friendly, permutation_importance_table
from churn.features import ChurnFeatures
from churn.predict import recommend, revenue_at_risk, score

ROOT = Path(__file__).parent
BLUE, ORANGE, GREEN, RED, GREY = "#2563eb", "#f97316", "#10b981", "#ef4444", "#94a3b8"
BAND_COLORS = {"High": RED, "Medium": ORANGE, "Low": GREEN}
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [BLUE, ORANGE, GREEN, "#a855f7", RED]

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")
st.markdown(
    """<style>
.block-container{padding-top:4.5rem}  /* leave room for Streamlit's header bar */
.kpi{background:linear-gradient(135deg,#eff6ff,#f8fafc);border:1px solid #dbeafe;border-radius:14px;padding:14px 18px}
.kpi .v{font-size:1.5rem;font-weight:700;color:#1d4ed8;line-height:1.2}.kpi .l{font-size:.85rem;color:#475569}
.band{display:inline-block;padding:4px 14px;border-radius:999px;color:white;font-weight:600}
</style>""",
    unsafe_allow_html=True,
)


def kpi(col, label, value):
    col.markdown(
        f"<div class='kpi'><div class='v'>{value}</div><div class='l'>{label}</div></div>", unsafe_allow_html=True
    )


@st.cache_data
def data() -> pd.DataFrame:
    return load_clean()


@st.cache_resource(show_spinner="Training the model for the first time (about 30 seconds)...")
def model() -> modeling.LoadedModel:
    try:
        return modeling.load()
    except (FileNotFoundError, RuntimeError):
        modeling.save(modeling.train_and_select(load_clean(), tune_iter=10))
        return modeling.load()


@st.cache_data(show_spinner="Measuring feature importance...")
def importance(_m: modeling.LoadedModel, key: str) -> pd.DataFrame:
    tf = _m.test_frame
    return permutation_importance_table(_m.pipeline, tf[INPUT_COLUMNS], tf["Churn"])


@st.cache_data(show_spinner="Computing explanations...")
def mean_contrib(_m: modeling.LoadedModel, key: str) -> pd.Series:
    tf = _m.test_frame
    c = contributions(_m.pipeline, tf[INPUT_COLUMNS], background=data()[INPUT_COLUMNS])
    return c.abs().mean().sort_values(ascending=False) if not c.empty else pd.Series(dtype=float)


df = data()
m = model()
meta = m.metadata
key = meta["trained_at"]

with st.sidebar:
    st.title("📉 Churn Prediction")
    st.caption("Which telecom customers are about to leave, why, and what to do about it.")
    st.markdown(
        f"**Model:** {meta['model_name']}  \n**Trained:** {meta['trained_at'][:16].replace('T', ' ')} UTC  \n"
        f"**Decision threshold:** {m.threshold:.2f}  \n**Test ROC-AUC:** {meta['test_metrics']['roc_auc']:.3f}  \n"
        f"**Test PR-AUC:** {meta['test_metrics']['pr_auc']:.3f}"
    )
    if st.button("Retrain model", help="Compare all models again, tune the best one and save it."):
        with st.spinner("Training..."):
            modeling.save(modeling.train_and_select(load_clean(), tune_iter=10))
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.caption("Data: IBM Telco Customer Churn sample, 7,043 customers (public dataset).")

st.title("Customer Churn Prediction")
st.markdown(
    "A telecom company loses customers every month. This app finds **which customers are likely to leave**, "
    "**why** (the factors behind each prediction), and **what to do** to keep them, with the revenue at stake. "
    "Use the tabs: explore what drives churn, check how accurate the model is, look inside its decisions, "
    "score one customer, or upload a list of customers to score."
)

tabs = st.tabs(
    ["📊 Churn drivers", "🏆 Model performance", "🔍 Explainability", "👤 Predict a customer", "📁 Score a file"]
)

# ------------------------------------------------------------ churn drivers
with tabs[0]:
    churned = df[df["Churn"] == 1]
    c = st.columns(4)
    kpi(c[0], "Customers", f"{len(df):,}")
    kpi(c[1], "Churn rate", f"{df['Churn'].mean():.1%}")
    kpi(c[2], "Monthly revenue lost to churn", f"${churned['MonthlyCharges'].sum():,.0f}")
    kpi(
        c[3],
        "Avg bill: churned vs stayed",
        f"${churned['MonthlyCharges'].mean():.0f} vs ${df.loc[df['Churn'] == 0, 'MonthlyCharges'].mean():.0f}",
    )
    st.write("")
    eng = ChurnFeatures().transform(df[INPUT_COLUMNS]).assign(Churn=df["Churn"])

    def rate_chart(col, title, order=None):
        r = eng.groupby(col, observed=True)["Churn"].agg(["mean", "size"]).reset_index()
        r.columns = [col, "churn_rate", "customers"]
        if order:
            r[col] = pd.Categorical(r[col], order, ordered=True)
            r = r.sort_values(col)
        else:
            r = r.sort_values("churn_rate", ascending=False)
        fig = px.bar(
            r,
            x=col,
            y="churn_rate",
            text=r["churn_rate"].map("{:.0%}".format),
            hover_data={"customers": True},
            labels={"churn_rate": "Churn rate", col: ""},
        )
        fig.add_hline(y=df["Churn"].mean(), line_dash="dot", line_color=GREY, annotation_text="average")
        fig.update_layout(title=title, yaxis_tickformat=".0%", height=330, margin=dict(t=50, b=10))
        return fig

    a, b = st.columns(2)
    a.plotly_chart(rate_chart("Contract", "Churn rate by contract"), width="stretch")
    b.plotly_chart(
        rate_chart("tenure_group", "Churn rate by customer age", ["0-6m", "7-12m", "1-2y", "2-4y", "4y+"]),
        width="stretch",
    )
    a, b = st.columns(2)
    a.plotly_chart(rate_chart("PaymentMethod", "Churn rate by payment method"), width="stretch")
    b.plotly_chart(rate_chart("InternetService", "Churn rate by internet service"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(rate_chart("num_services", "Churn rate by number of add-on services"), width="stretch")
    fig = px.histogram(
        df.assign(Status=df["Churn"].map({1: "Churned", 0: "Stayed"})),
        x="MonthlyCharges",
        color="Status",
        barmode="overlay",
        nbins=40,
        opacity=0.65,
        color_discrete_map={"Churned": RED, "Stayed": BLUE},
    )
    fig.update_layout(title="Monthly charges: churned vs stayed", height=330, margin=dict(t=50, b=10))
    b.plotly_chart(fig, width="stretch")

# --------------------------------------------------------- model performance
with tabs[1]:
    st.subheader("Model comparison (5-fold cross-validation on the training set)")
    cv = m.cv_table.copy()
    show = cv[["model", "roc_auc", "pr_auc", "precision", "recall", "f1", "fit_seconds"]].rename(
        columns={
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "fit_seconds": "CV time (s)",
        }
    )
    st.dataframe(
        show.style.format(precision=3).highlight_max(subset=["ROC-AUC", "PR-AUC", "F1"], color="#dbeafe"),
        width="stretch",
        hide_index=True,
    )
    long = cv.melt(
        id_vars="model",
        value_vars=["roc_auc", "pr_auc", "precision", "recall", "f1"],
        var_name="metric",
        value_name="score",
    )
    st.plotly_chart(px.bar(long, x="metric", y="score", color="model", barmode="group", height=330), width="stretch")
    st.caption(
        "The model with the best PR-AUC is tuned and kept. PR-AUC focuses on the churners (27% of customers), "
        "so it is more informative than accuracy here."
    )

    st.subheader(f"Final check on the held-out test set ({meta['rows_test']:,} customers never used in training)")
    tf = m.test_frame
    y, p = tf["Churn"].values, tf["churn_probability"].values
    t = st.slider(
        "Decision threshold",
        0.05,
        0.95,
        float(round(m.threshold, 2)),
        0.01,
        help="Customers with a probability at or above this are flagged as likely to churn.",
    )
    met = modeling.metrics_at(y, p, t)
    c = st.columns(6)
    c[0].metric("ROC-AUC", f"{met['roc_auc']:.3f}", f"{met['roc_auc'] - 0.5:+.3f} vs random")
    c[1].metric("PR-AUC", f"{met['pr_auc']:.3f}", f"{met['pr_auc'] - meta['baseline']['pr_auc']:+.3f} vs no model")
    c[2].metric("Precision", f"{met['precision']:.1%}")
    c[3].metric("Recall", f"{met['recall']:.1%}")
    c[4].metric("F1", f"{met['f1']:.3f}")
    c[5].metric("Accuracy", f"{met['accuracy']:.1%}")
    a, b, cc = st.columns(3)
    roc = m.test_curves["roc"]
    fig = go.Figure(
        [
            go.Scatter(x=roc["fpr"], y=roc["tpr"], name="model", line=dict(color=BLUE, width=3)),
            go.Scatter(x=[0, 1], y=[0, 1], name="random", line=dict(color=GREY, dash="dot")),
        ]
    )
    fig.update_layout(
        title="ROC curve",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        height=360,
        template="plotly_white",
        showlegend=False,
    )
    a.plotly_chart(fig, width="stretch")
    pr = m.test_curves["pr"]
    fig = go.Figure(
        [
            go.Scatter(x=pr["recall"], y=pr["precision"], line=dict(color=ORANGE, width=3)),
            go.Scatter(x=[0, 1], y=[y.mean()] * 2, line=dict(color=GREY, dash="dot")),
        ]
    )
    fig.update_layout(
        title="Precision-recall curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=360,
        template="plotly_white",
        showlegend=False,
    )
    b.plotly_chart(fig, width="stretch")
    cm = np.array([[met["tn"], met["fp"]], [met["fn"], met["tp"]]])
    fig = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale="Blues",
        x=["Predicted stay", "Predicted churn"],
        y=["Actually stayed", "Actually churned"],
    )
    fig.update_layout(title=f"Confusion matrix at {t:.2f}", height=360, coloraxis_showscale=False)
    cc.plotly_chart(fig, width="stretch")

    st.subheader("What is the right threshold for the business?")
    st.caption(
        "Contacting a customer costs money; saving a churner earns their future revenue. "
        "Change the assumptions to see which threshold makes the most money on the test set."
    )
    a, b, c = st.columns(3)
    value = a.number_input("Value of a saved customer ($, 12 months)", 100, 5000, int(tf["MonthlyCharges"].mean() * 12))
    cost = b.number_input("Cost of a retention offer ($)", 0, 1000, 50)
    success = c.slider("Share of contacted churners who stay", 0.05, 1.0, 0.3, 0.05)
    best_t, best_profit = modeling.best_profit_threshold(y, p, value, cost, success)
    ts = np.linspace(0.05, 0.95, 91)
    profit = [((p >= x) & (y == 1)).sum() * success * value - (p >= x).sum() * cost for x in ts]
    fig = px.line(x=ts, y=profit, labels={"x": "Threshold", "y": "Expected profit on test set ($)"})
    fig.add_vline(x=best_t, line_dash="dash", line_color=GREEN, annotation_text=f"best {best_t:.2f}")
    fig.update_layout(height=320)
    st.plotly_chart(fig, width="stretch")
    st.info(
        f"With these assumptions, contacting customers above **{best_t:.2f}** gives the highest expected profit: "
        f"**${best_profit:,.0f}** on these {len(tf):,} test customers "
        f"({int((p >= best_t).sum()):,} contacted)."
    )

# ------------------------------------------------------------ explainability
with tabs[2]:
    a, b = st.columns(2)
    with a:
        st.subheader("Permutation importance")
        imp = importance(m, key).head(12)
        fig = px.bar(
            imp.sort_values("importance"),
            x="importance",
            y="label",
            orientation="h",
            error_x="std",
            labels={"importance": "Drop in PR-AUC when shuffled", "label": ""},
            height=460,
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("How much the model's PR-AUC falls when one column is randomly shuffled on the test set.")
    with b:
        st.subheader("Average contribution per customer")
        mc = mean_contrib(m, key)
        if mc.empty:
            st.info("Install `shap` to see per-customer contributions for this model type.")
        else:
            frame = mc.head(12).rename(index=friendly).sort_values().reset_index()
            frame.columns = ["feature", "mean_abs"]
            fig = px.bar(
                frame,
                x="mean_abs",
                y="feature",
                orientation="h",
                height=460,
                labels={"mean_abs": "Mean |contribution|", "feature": ""},
                color_discrete_sequence=[ORANGE],
            )
            st.plotly_chart(fig, width="stretch")
            st.caption("SHAP values (or exact linear contributions) averaged over the test customers.")
    st.subheader("What the data says")
    rates = df.groupby("Contract")["Churn"].mean()
    new = df.loc[df["tenure"] <= 6, "Churn"].mean()
    old = df.loc[df["tenure"] > 48, "Churn"].mean()
    echk = df.groupby("PaymentMethod")["Churn"].mean()
    st.markdown(
        f"- **Contract is the clearest signal.** Month-to-month customers churn at {rates['Month-to-month']:.0%}, "
        f"one-year at {rates['One year']:.0%} and two-year at {rates['Two year']:.0%}.\n"
        f"- **The first months are the riskiest.** {new:.0%} of customers with 6 months or less left, "
        f"versus {old:.0%} of those with more than 4 years.\n"
        f"- **Electronic check payers churn at {echk['Electronic check']:.0%}**, against "
        f"{echk.drop('Electronic check').mean():.0%} on average for the other methods.\n"
        f"- **Fibre customers without tech support or online security** are a high-risk group: "
        f"{df[(df['InternetService'] == 'Fiber optic') & (df['TechSupport'] == 'No') & (df['OnlineSecurity'] == 'No')]['Churn'].mean():.0%} churned.\n"
        "These are associations in this dataset; a retention experiment is the way to prove cause."
    )

# ------------------------------------------------------------- one customer
with tabs[3]:
    st.subheader("Enter a customer's details")
    with st.form("customer"):
        a, b, c = st.columns(3)
        row = {
            "gender": a.selectbox("Gender", ["Female", "Male"]),
            "SeniorCitizen": a.selectbox("Senior citizen", ["No", "Yes"]),
            "Partner": a.selectbox("Partner", ["No", "Yes"]),
            "Dependents": a.selectbox("Dependents", ["No", "Yes"]),
            "tenure": a.slider("Months as a customer", 0, 72, 5),
            "Contract": b.selectbox("Contract", ["Month-to-month", "One year", "Two year"]),
            "PaymentMethod": b.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            ),
            "PaperlessBilling": b.selectbox("Paperless billing", ["Yes", "No"]),
            "MonthlyCharges": b.number_input("Monthly charges ($)", 0.0, 200.0, 85.0, 0.5),
            "PhoneService": b.selectbox("Phone service", ["Yes", "No"]),
            "MultipleLines": b.selectbox("Multiple lines", ["No", "Yes", "No phone service"]),
            "InternetService": c.selectbox("Internet service", ["Fiber optic", "DSL", "No"]),
        }
        for svc in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]:
            row[svc] = c.selectbox(friendly(svc), ["No", "Yes", "No internet service"], key=svc)
        submitted = st.form_submit_button("Predict churn risk", type="primary")
    if submitted:
        if row["InternetService"] == "No":
            for svc in [
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
            ]:
                row[svc] = "No internet service"
        if row["PhoneService"] == "No":
            row["MultipleLines"] = "No phone service"
        row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
        res = score(m.pipeline, pd.DataFrame([row]), m.threshold, background=df[INPUT_COLUMNS])
        r = res.iloc[0]
        a, b = st.columns([1, 2])
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=r["churn_probability"] * 100,
                number={"suffix": "%"},
                title={"text": "Churn probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": BAND_COLORS[r["risk_band"]]},
                    "threshold": {"line": {"color": "black", "width": 3}, "value": m.threshold * 100},
                },
            )
        )
        fig.update_layout(height=280, margin=dict(t=60, b=0))
        a.plotly_chart(fig, width="stretch")
        with b:
            st.markdown(
                f"<span class='band' style='background:{BAND_COLORS[r['risk_band']]}'>{r['risk_band']} risk</span>",
                unsafe_allow_html=True,
            )
            if r.get("top_reasons"):
                st.markdown("**Main reasons**\n" + "\n".join(f"- {x}" for x in str(r["top_reasons"]).split(" | ")))
            st.markdown("**Suggested actions**\n" + "\n".join(f"- {x}" for x in recommend(r)))
            st.caption("TotalCharges is estimated as months × monthly charges for a manual entry.")

# ---------------------------------------------------------------- batch file
with tabs[4]:
    st.subheader("Score a list of customers")
    st.caption("Upload a CSV with the same columns as the Telco dataset (customerID and Churn are optional).")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not read the CSV: {exc}")
            st.stop()
    else:
        raw = load_raw().sample(500, random_state=7)
        st.info("Showing 500 example customers from the dataset. Upload a file to score your own.")
    try:
        scored = score(m.pipeline, raw, m.threshold, background=df[INPUT_COLUMNS])
    except SchemaError as exc:
        st.error(f"This file can't be scored: {exc}")
        st.stop()
    counts = scored["risk_band"].value_counts()
    c = st.columns(4)
    kpi(c[0], "Customers scored", f"{len(scored):,}")
    kpi(c[1], "High risk", f"{counts.get('High', 0):,}")
    kpi(c[2], "Medium risk", f"{counts.get('Medium', 0):,}")
    kpi(c[3], "Expected revenue at risk (12 months)", f"${revenue_at_risk(scored):,.0f}")
    st.write("")
    a, b = st.columns([1, 2])
    pie = counts.reindex(["High", "Medium", "Low"]).fillna(0).reset_index()
    pie.columns = ["band", "customers"]
    a.plotly_chart(
        px.pie(
            pie, names="band", values="customers", hole=0.55, color="band", color_discrete_map=BAND_COLORS,
            title="Customers by risk band",
        )
        .update_traces(textinfo="label+percent", textposition="inside", sort=False)
        .update_layout(height=320, margin=dict(t=50, b=10), showlegend=False),
        width="stretch",
    )
    fig = px.histogram(
        scored, x="churn_probability", color="risk_band", nbins=40, color_discrete_map=BAND_COLORS,
        category_orders={"risk_band": ["High", "Medium", "Low"]},
        labels={"churn_probability": "Predicted churn probability", "risk_band": "Risk"},
        title="How likely each customer is to leave",
    )
    fig.add_vline(x=m.threshold, line_dash="dash", annotation_text="decision threshold", annotation_position="top")
    fig.update_layout(height=320, margin=dict(t=50, b=10), yaxis_title="Customers", xaxis_tickformat=".0%",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""))
    b.plotly_chart(fig, width="stretch")
    bands = st.multiselect("Show risk bands", ["High", "Medium", "Low"], default=["High", "Medium"])
    cols = [
        c
        for c in [
            "customerID",
            "churn_probability",
            "risk_band",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "top_reasons",
            "recommended_actions",
            "Churn",
        ]
        if c in scored.columns
    ]
    view = scored[scored["risk_band"].isin(bands)].sort_values("churn_probability", ascending=False)[cols]
    st.dataframe(
        view,
        width="stretch",
        hide_index=True,
        column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability", min_value=0, max_value=1, format="%.2f"
            )
        },
    )
    st.download_button(
        "⬇️ Download predictions (CSV)", scored.to_csv(index=False).encode("utf-8"), "churn_predictions.csv", "text/csv"
    )
