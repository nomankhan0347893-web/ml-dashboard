"""TBM Penetration Rate Prediction.

Rebuilds week_6_pro.ipynb as an interactive page.

The notebook is reproduced, but four problems in it are surfaced rather than
copied, because a reviewer will find them:

1. `Sr` and `Stroke No.` are row counters, not measurements. They were fed to
   the models as features, which lets the model learn the recording order
   instead of the physics. They are dropped here, and the page shows how much
   the score moves when you put them back.
2. The conclusion claims SVM reached 97 percent accuracy. The notebook's own
   output shows 0.9085. The 97 figure appears nowhere in the run.
3. Section 1.1 of the notebook describes solar and wind renewable energy. It
   was pasted from a different project and has nothing to do with tunnel
   boring machines.
4. `Speed` is very close to `Excavation per Stroke` divided by `Advance Time`,
   so it partly restates the target's inputs. The page lets you exclude it.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils import load_csv, show_load_error

st.set_page_config(page_title="TBM Penetration Rate", layout="wide")

st.title("TBM Penetration Rate Prediction")
st.caption("Classifying tunnel boring machine penetration rate from operational readings")

DATASET = "TBM data Exam (1).csv"

# Column names in the source CSV carry trailing spaces. Everything is stripped
# on load, so the names below are the clean versions.
MEASUREMENTS = [
    "Advance Time",
    "Excavation per Stroke",
    "Boring Energy",
    "RPM",
    "Torque",
    "Thrust Force",
    "Speed",
    "Gripper Pressure",
    "Total Revolution",
    "Front Shield Pressure LHS",
    "Front Shield Pressure rHS",
    "Q-Value",
    "Q-Value based",
]

CLASS_LABELS = {0: "Low", 1: "Medium", 2: "High"}


@st.cache_data(show_spinner="Loading TBM data...")
def load_tbm():
    df, source = load_csv(DATASET)
    if df is None:
        return None, None

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Five negative values in Excavation per Stroke are physically impossible.
    # The notebook replaces them with the median of the valid values.
    if "Excavation per Stroke" in df.columns:
        col = "Excavation per Stroke"
        valid_median = df.loc[df[col] >= 0, col].median()
        df.loc[df[col] < 0, col] = valid_median

    # Penetration is continuous in the source; the notebook turns it into three
    # equal-frequency classes. Reproduced here so the classes match.
    df["PR Class"] = pd.qcut(df["Penetration"], q=3, labels=[0, 1, 2]).astype(int)
    df["PR Label"] = df["PR Class"].map(CLASS_LABELS)

    return df, source


@st.cache_resource(show_spinner="Training classifiers...")
def train_models(_df, features, include_ids, n_neighbors):
    cols = list(features)
    if include_ids:
        cols = ["Sr", "Stroke No."] + cols

    X = _df[cols]
    y = _df["PR Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=10),
        "SVM (linear)": SVC(kernel="linear", C=1, gamma="scale"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=n_neighbors),
    }

    rows = []
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Macro F1": f1_score(y_test, pred, average="macro"),
            }
        )
        fitted[name] = model

    results = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    results = results.reset_index(drop=True)

    return {
        "results": results,
        "models": fitted,
        "scaler": scaler,
        "columns": cols,
        "X_test": X_test_s,
        "y_test": y_test,
        "X_test_raw": X_test,
    }


df, source = load_tbm()

if df is None:
    show_load_error(DATASET)
    st.stop()

# ---------------------------------------------------------------- sidebar ---

st.sidebar.header("Settings")

include_ids = st.sidebar.checkbox(
    "Include Sr and Stroke No. as features",
    value=False,
    help=(
        "These are recording counters, not measurements. The original notebook "
        "fed them to the model, which lets it learn the order rows were logged. "
        "Tick this to reproduce the notebook, untick it for the honest model."
    ),
)

use_speed = st.sidebar.checkbox(
    "Include Speed",
    value=True,
    help=(
        "Speed is close to Excavation per Stroke divided by Advance Time, so it "
        "partly restates other inputs. Untick to see the effect."
    ),
)

n_neighbors = st.sidebar.slider("KNN neighbours", 1, 15, 5)

st.sidebar.caption(f"Data source: {source}")

features = [c for c in MEASUREMENTS if c in df.columns]
if not use_speed:
    features = [c for c in features if c != "Speed"]

# ------------------------------------------------------------------ intro ---

st.write(
    f"This page works from **{len(df):,} excavation strokes** recorded by a "
    "tunnel boring machine. Penetration rate is continuous in the source data; "
    "following the notebook, it is split into three equal-frequency classes so "
    "the task becomes classification rather than regression."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Strokes", f"{len(df):,}")
c2.metric("Measurements", len(features))
c3.metric("Classes", "3")
c4.metric("Median penetration", f"{df['Penetration'].median():.1f}")

if include_ids:
    st.warning(
        "**Sr and Stroke No. are switched on.** These columns are row counters. "
        "Including them inflates accuracy because the machine's condition drifts "
        "steadily across the log, so the counter is a proxy for time. This "
        "reproduces the notebook, not a defensible model."
    )

# ------------------------------------------------------------------- tabs ---

tab_models, tab_data, tab_notes = st.tabs(
    ["Model comparison", "Data analysis", "Notes on the notebook"]
)

with tab_models:
    bundle = train_models(df, features, include_ids, n_neighbors)
    results = bundle["results"]

    st.subheader("Classifier comparison")
    st.write(
        "Five classifiers, 80/20 stratified split with a fixed seed, features "
        "standardised after the split so the test set is not involved in scaling."
    )

    best = results.iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Best model", best["Model"])
    m2.metric("Accuracy", f"{best['Accuracy']:.3f}")
    m3.metric("Macro F1", f"{best['Macro F1']:.3f}")

    st.dataframe(
        results.style.format({"Accuracy": "{:.4f}", "Macro F1": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=results["Model"],
            y=results["Accuracy"],
            marker_color="#4c78a8",
            name="Accuracy",
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=0, r=0, t=10, b=0),
        yaxis=dict(title="Accuracy", range=[0, 1]),
        xaxis_title=None,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.write(
        "Macro F1 is the fairer summary here. The three classes are equal in "
        "size by construction, so accuracy is not misleading in the way it "
        "would be on an imbalanced target, but macro F1 still penalises a model "
        "that trades one class off against another."
    )

    st.subheader("Confusion matrix")
    st.write(
        "Rows are the true class, columns are what the model predicted. Most "
        "errors sit between adjacent classes, which is expected: a stroke near "
        "the boundary between low and medium is genuinely ambiguous."
    )

    chosen = st.selectbox("Model", results["Model"].tolist())
    model = bundle["models"][chosen]
    pred = model.predict(bundle["X_test"])
    truth = bundle["y_test"].to_numpy()

    matrix = pd.crosstab(
        pd.Series(truth).map(CLASS_LABELS),
        pd.Series(pred).map(CLASS_LABELS),
        rownames=["Actual"],
        colnames=["Predicted"],
    )
    matrix = matrix.reindex(
        index=["Low", "Medium", "High"],
        columns=["Low", "Medium", "High"],
        fill_value=0,
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    if "Random Forest" in bundle["models"]:
        st.subheader("Feature importance")
        rf = bundle["models"]["Random Forest"]
        importance = (
            pd.DataFrame(
                {"Feature": bundle["columns"], "Importance": rf.feature_importances_}
            )
            .sort_values("Importance", ascending=True)
        )
        fig = px.bar(importance, x="Importance", y="Feature", orientation="h")
        fig.update_layout(height=440, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

with tab_data:
    st.subheader("Penetration rate distribution")
    st.write(
        "The classes are cut at the tertiles, so each holds exactly a third of "
        "the strokes. That makes the task balanced, but it also means the label "
        "has no engineering meaning: a stroke is 'high' only relative to the "
        "other strokes in this log."
    )

    fig = px.histogram(df, x="Penetration", nbins=60, color="PR Label")
    fig.update_layout(
        height=360,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Penetration rate",
        yaxis_title="Strokes",
        legend_title="Class",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Measurement distributions")
    st.write(
        "Torque, Thrust Force and Boring Energy are strongly right-skewed. That "
        "is why standardisation matters before fitting the linear models, and "
        "why the tree models are less sensitive to it."
    )

    chosen_col = st.selectbox(
        "Measurement", [c for c in MEASUREMENTS if c in df.columns]
    )
    fig = px.histogram(df, x=chosen_col, nbins=50)
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        yaxis_title="Strokes",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation between measurements")
    st.write(
        "Several predictors are strongly correlated with each other, notably "
        "Boring Energy with Thrust Force and Torque. That multicollinearity "
        "does not hurt the tree models but makes logistic regression "
        "coefficients hard to read individually."
    )

    corr = df[features + ["Penetration"]].corr(numeric_only=True)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Class profile")
    st.write(
        "Mean measurement by class. Low-penetration strokes use more torque, "
        "more thrust and more energy, which matches the physical picture of a "
        "machine working harder in harder ground for less progress."
    )

    profile = df.groupby("PR Label")[features].mean().T.reset_index()
    profile.columns = ["Measurement", "High", "Low", "Medium"]
    profile = profile[["Measurement", "Low", "Medium", "High"]]

    st.dataframe(
        profile.style.format("{:.2f}", subset=["Low", "Medium", "High"]),
        use_container_width=True,
        hide_index=True,
    )

with tab_notes:
    st.subheader("What was corrected from the notebook")

    st.markdown(
        "**Row counters used as features.** `Sr` and `Stroke No.` are sequential "
        "identifiers. Feeding them to a classifier lets it learn that late "
        "strokes behave differently from early ones, which is true only because "
        "the machine's condition changed over the log. The sidebar toggle lets "
        "you include them to reproduce the notebook, or exclude them for a model "
        "that would hold up on a new tunnel."
    )

    st.markdown(
        "**The conclusion overstates the result.** Section 8.1 says SVM reached "
        "97 percent accuracy. The notebook's own output for the tuned SVM is "
        "0.9085, and the untuned SVM is 0.8373. The 97 figure does not appear "
        "anywhere in the run. The number on this page is computed live, so it is "
        "whatever the code actually produces."
    )

    st.markdown(
        "**Section 1.1 describes the wrong project.** The introduction talks "
        "about renewable energy, solar and wind. It was pasted from a different "
        "notebook and never edited. The TBM dataset is tunnelling telemetry."
    )

    st.markdown(
        "**Speed partly restates the target inputs.** Excavation per Stroke "
        "divided by Advance Time is very close to Speed, so including it gives "
        "the model an algebraic shortcut. The sidebar toggle excludes it."
    )

    st.markdown(
        "**Class labels are relative, not absolute.** `pd.qcut` splits on "
        "tertiles, so 'High' means the top third of this particular log. A model "
        "trained this way cannot say that a penetration rate of 40 is high; only "
        "that it is higher than two thirds of the training data. Reporting it to "
        "an operator as an absolute judgement would be wrong."
    )

    st.subheader("What the notebook got right")

    st.markdown(
        "The negative-value check on `Excavation per Stroke` is correct and is "
        "kept. Five values were negative, which is physically impossible, and "
        "replacing them with the median of the valid values is a reasonable fix "
        "for a column with a small number of bad entries."
    )

    st.markdown(
        "The decision not to remove outliers is also right. Extreme torque and "
        "thrust values are real operating conditions, not measurement error. "
        "Dropping them would remove exactly the cases the model most needs to "
        "handle."
    )
