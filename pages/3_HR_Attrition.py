"""HR Analytics: Employee Attrition Prediction.

Rebuilds Projects/week_07_project/week_7_pro.ipynb as an interactive page.

Three things in the source notebook are corrected rather than reproduced:

1. `EmployeeCount`, `Over18` and `StandardHours` are constant in this dataset.
   A column with one distinct value carries no information, and the notebook
   left them in. They are dropped here.
2. `EmployeeNumber` is an identifier. Left in, it lets the model memorise rows.
   Dropped.
3. Attrition is 16 percent of the data. A model that predicts "stays" for
   everyone scores 84 percent accuracy while catching no leavers at all. The
   page leads with recall and PR-AUC for that reason, not accuracy.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import load_csv, show_load_error

st.set_page_config(page_title="HR Attrition", layout="wide")

st.title("HR Analytics: Employee Attrition Prediction")
st.caption("Predicting which employees leave, and why accuracy is the wrong metric")

DATASET = "Projects/week_07_project/HR-Employee-Attrition.csv"

# Constant columns: one distinct value, no signal.
CONSTANT_COLUMNS = ["EmployeeCount", "Over18", "StandardHours"]

# Identifiers: memorising these is not learning.
ID_COLUMNS = ["EmployeeNumber"]

TARGET = "Attrition"


@st.cache_data(show_spinner="Loading HR data...")
def load_hr():
    df, source = load_csv(DATASET)
    if df is None:
        return None, None

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    df = df.drop(
        columns=[c for c in CONSTANT_COLUMNS + ID_COLUMNS if c in df.columns]
    )

    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)

    return df, source


@st.cache_resource(show_spinner="Training classifiers...")
def train_models(_df, threshold, n_estimators):
    y = _df[TARGET]
    X = _df.drop(columns=[TARGET])

    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    rows = []
    fitted = {}
    curves = {}

    for name, model in candidates.items():
        model.fit(X_train_s, y_train)
        proba = model.predict_proba(X_test_s)[:, 1]
        pred = (proba >= threshold).astype(int)

        rows.append(
            {
                "Model": name,
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1": f1_score(y_test, pred, zero_division=0),
                "ROC AUC": roc_auc_score(y_test, proba),
                "PR AUC": average_precision_score(y_test, proba),
                "Accuracy": accuracy_score(y_test, pred),
            }
        )
        fitted[name] = model
        curves[name] = proba

    results = pd.DataFrame(rows).sort_values("PR AUC", ascending=False)
    results = results.reset_index(drop=True)

    return {
        "results": results,
        "models": fitted,
        "proba": curves,
        "X_test": X_test_s,
        "y_test": y_test,
        "columns": list(X.columns),
    }


df, source = load_hr()

if df is None:
    show_load_error(DATASET)
    st.stop()

# ---------------------------------------------------------------- sidebar ---

st.sidebar.header("Settings")

threshold = st.sidebar.slider(
    "Decision threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help=(
        "Probability above which an employee is flagged as likely to leave. "
        "Lowering it catches more leavers at the cost of more false alarms."
    ),
)

n_estimators = st.sidebar.slider("Random Forest trees", 50, 400, 200, 50)

st.sidebar.caption(f"Data source: {source}")

# ------------------------------------------------------------------ intro ---

leavers = int(df[TARGET].sum())
stayers = len(df) - leavers
rate = leavers / len(df)

st.write(
    f"This page works from **{len(df):,} employee records**. "
    f"**{leavers} people left** ({rate:.1%}) and {stayers:,} stayed. "
    "That imbalance is the central problem on this page."
)

st.info(
    f"**A model that predicts 'stays' for everyone would score "
    f"{(1 - rate):.1%} accuracy** and catch zero leavers. Accuracy is "
    "therefore close to useless here. The metrics below are recall and PR-AUC, "
    "which measure how well the model actually finds the people who leave."
)

# ------------------------------------------------------------------- tabs ---

tab_models, tab_data, tab_notes = st.tabs(
    ["Model comparison", "Data analysis", "Notes on the notebook"]
)

with tab_models:
    bundle = train_models(df, threshold, n_estimators)
    results = bundle["results"]

    st.subheader("Classifier comparison")
    st.write(
        f"Two classifiers at a decision threshold of {threshold:.2f}, trained on "
        "an 80/20 stratified split with balanced class weights. Sorting is by "
        "PR-AUC, because that is the metric that stays honest on a 16 percent "
        "positive class."
    )

    best = results.iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Best model", best["Model"])
    m2.metric("Recall", f"{best['Recall']:.2f}")
    m3.metric("PR AUC", f"{best['PR AUC']:.3f}")

    st.dataframe(
        results.style.format(
            {
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1": "{:.3f}",
                "ROC AUC": "{:.3f}",
                "PR AUC": "{:.3f}",
                "Accuracy": "{:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.write(
        "Compare the Accuracy column with the Recall column. The baseline "
        f"accuracy of predicting 'stays' for everyone is {(1 - rate):.3f}, so "
        "any model here that reports high accuracy without high recall is doing "
        "nothing useful."
    )

    st.subheader("Confusion matrix")
    st.write(
        "The bottom-right cell is the leavers the model caught. The bottom-left "
        "cell is the leavers it missed, which is the expensive error for an HR "
        "team: a missed leaver means no retention conversation happened."
    )

    chosen = st.selectbox("Model", results["Model"].tolist())
    proba = bundle["proba"][chosen]
    y_test = bundle["y_test"]
    pred = (proba >= threshold).astype(int)

    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["Actually stayed", "Actually left"],
        columns=["Predicted stayed", "Predicted left"],
    )

    fig = px.imshow(
        cm_df, text_auto=True, color_continuous_scale="Blues", aspect="auto"
    )
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Caught leavers", int(cm[1][1]))
    c2.metric("Missed leavers", int(cm[1][0]))
    c3.metric("False alarms", int(cm[0][1]))

    st.subheader("Threshold trade-off")
    st.write(
        "Moving the threshold trades false alarms against missed leavers. There "
        "is no correct setting: it depends on how much a retention conversation "
        "costs compared with losing someone."
    )

    sweep = []
    for t in np.arange(0.05, 0.96, 0.05):
        p = (proba >= t).astype(int)
        sweep.append(
            {
                "Threshold": t,
                "Precision": precision_score(y_test, p, zero_division=0),
                "Recall": recall_score(y_test, p, zero_division=0),
            }
        )
    sweep_df = pd.DataFrame(sweep)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df["Threshold"],
            y=sweep_df["Precision"],
            mode="lines+markers",
            name="Precision",
            line=dict(color="#4c78a8"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_df["Threshold"],
            y=sweep_df["Recall"],
            mode="lines+markers",
            name="Recall",
            line=dict(color="#f58518"),
        )
    )
    fig.add_vline(x=threshold, line_dash="dash", line_color="#888")
    fig.update_layout(
        height=360,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Decision threshold",
        yaxis_title="Score",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("What drives the prediction")
    rf = bundle["models"]["Random Forest"]
    importance = (
        pd.DataFrame(
            {"Feature": bundle["columns"], "Importance": rf.feature_importances_}
        )
        .sort_values("Importance", ascending=False)
        .head(20)
    )

    fig = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
    )
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Overtime, stock options, monthly income and years at the company "
        "dominate. Job role and department appear as one-hot columns and are "
        "split across several bars, which understates their combined weight."
    )

with tab_data:
    st.subheader("Attrition rate by group")
    st.write(
        "Group rates are more informative than overall importance for an HR "
        "audience, because they name the population rather than the column."
    )

    segment = st.selectbox(
        "Segment by",
        [
            "OverTime",
            "JobRole",
            "Department",
            "MaritalStatus",
            "BusinessTravel",
            "JobLevel",
        ],
    )

    grouped = (
        df.groupby(segment)[TARGET]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Attrition rate", "count": "Employees"})
        .sort_values("Attrition rate", ascending=False)
    )

    fig = px.bar(
        grouped,
        x=segment,
        y="Attrition rate",
        text="Employees",
        color="Attrition rate",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        height=400,
        margin=dict(l=0, r=0, t=10, b=0),
        yaxis=dict(title="Attrition rate", tickformat=".0%"),
        xaxis_title=None,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        grouped.style.format({"Attrition rate": "{:.1%}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Numeric features by outcome")
    st.write(
        "Box plots of the numeric columns, split by whether the employee left. "
        "Where the two boxes overlap heavily, the feature carries little signal "
        "on its own."
    )

    numeric = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c != TARGET and df[c].nunique() > 2
    ]
    feature = st.selectbox("Numeric feature", numeric)

    plot_df = df.copy()
    plot_df["Outcome"] = plot_df[TARGET].map({1: "Left", 0: "Stayed"})

    fig = px.box(plot_df, x="Outcome", y=feature, color="Outcome")
    fig.update_layout(
        height=380,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
        xaxis_title=None,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation with attrition")
    st.write(
        "Pearson correlation against the binary target, sorted. These are "
        "univariate and do not account for overlap between features, so treat "
        "them as a first look rather than a ranking of causes."
    )

    corr = (
        df[numeric + [TARGET]]
        .corr(numeric_only=True)[TARGET]
        .drop(TARGET)
        .sort_values()
        .reset_index()
    )
    corr.columns = ["Feature", "Correlation"]

    fig = px.bar(
        corr,
        x="Correlation",
        y="Feature",
        orientation="h",
        color="Correlation",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
    )
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

with tab_notes:
    st.subheader("What was corrected from the notebook")

    st.markdown(
        "**Constant columns were left in.** `EmployeeCount` is 1 for every row, "
        "`Over18` is Y for every row, and `StandardHours` is 80 for every row. "
        "A column with a single distinct value has zero variance and cannot "
        "contribute to a split. They are dropped here."
    )

    st.markdown(
        "**`EmployeeNumber` was used as a feature.** It is a sequential "
        "identifier with no relationship to leaving. Including it gives the "
        "model a way to memorise individual rows in training, which shows up as "
        "importance and does not generalise. Dropped."
    )

    st.markdown(
        "**Accuracy was the headline metric.** Attrition is roughly 16 percent "
        "of the dataset. Predicting 'stays' for every employee scores about 84 "
        "percent and finds nobody who leaves. A model reporting 85 percent "
        "accuracy may be barely better than that. This page sorts by PR-AUC and "
        "leads with recall."
    )

    st.subheader("A caveat about what this predicts")

    st.markdown(
        "The model learns correlations present in one company's historical HR "
        "records. It does not tell you why anyone left, and it should not be "
        "used to make decisions about individuals. Its reasonable use is to rank "
        "a team by risk so that a manager has conversations in a sensible order, "
        "with the ranking treated as a prompt to look, not a verdict."
    )

    st.markdown(
        "Several of the strongest features are also sensitive personal "
        "attributes, including marital status and distance from home. A model "
        "built on those is not something to deploy without a serious look at "
        "whether it is fair, and that question is outside the scope of the "
        "notebook this page rebuilds."
    )
