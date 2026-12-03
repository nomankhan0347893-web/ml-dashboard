"""TempPredict: weather trend forecasting.

Rebuilds the analysis from week_5_pro.ipynb as an interactive page.

Two things in the original notebook are corrected here rather than reproduced:

1. The model comparison loop referenced `mse` and `r2` without ever assigning
   them, so it would raise NameError on the first iteration. The conclusion
   written below the loop also named Linear Regression as the winner, while the
   printed metrics showed Random Forest ahead on all three scores.
2. `Apparent Temperature (C)` was used as a feature. Apparent temperature is
   computed from temperature, humidity and wind speed, so predicting
   temperature from it comes close to reading the answer off the question. That
   is why every model scores R2 above 0.99. The sidebar toggle turns the
   feature off so the honest number is visible.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from utils import load_csv, show_load_error

st.set_page_config(page_title="TempPredict", layout="wide")

st.title("TempPredict: Weather Trend Forecasting")
st.caption("Predicting hourly temperature from eleven years of weather observations")

DATASET = "weatherHistory.csv"

NUMERIC_FEATURES = [
    "Apparent Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Pressure (millibars)",
]


@st.cache_data(show_spinner="Loading weather data...")
def load_weather():
    df, source = load_csv(DATASET)
    if df is None:
        return None, None

    df = df.copy()

    # Precip Type has 517 missing values; the notebook fills with the mode.
    if "Precip Type" in df.columns:
        df["Precip Type"] = df["Precip Type"].fillna(df["Precip Type"].mode()[0])

    # Parse the timestamp once and derive calendar features from it.
    df["timestamp"] = pd.to_datetime(df["Formatted Date"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "Temperature (C)"])

    df["Year"] = df["timestamp"].dt.year
    df["Month"] = df["timestamp"].dt.month
    df["Hour"] = df["timestamp"].dt.hour

    # Loud Cover is constant zero in this extract; Daily Summary is a free-text
    # description of the same day. Neither carries usable independent signal.
    df = df.drop(
        columns=[c for c in ("Loud Cover", "Daily Summary") if c in df.columns]
    )

    return df, source


@st.cache_resource(show_spinner="Training models...")
def train_models(_df, use_apparent: bool, n_estimators: int):
    features = [
        f
        for f in NUMERIC_FEATURES
        if (use_apparent or f != "Apparent Temperature (C)") and f in _df.columns
    ]

    X = _df[features]
    y = _df["Temperature (C)"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=n_estimators, random_state=42, n_jobs=-1
        ),
    }

    rows = []
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append(
            {
                "Model": name,
                "MAE (C)": mean_absolute_error(y_test, pred),
                "RMSE (C)": float(np.sqrt(mean_squared_error(y_test, pred))),
                "R2": r2_score(y_test, pred),
            }
        )
        fitted[name] = model

    results = pd.DataFrame(rows).sort_values("RMSE (C)").reset_index(drop=True)

    return {
        "features": features,
        "results": results,
        "models": fitted,
        "X_test": X_test,
        "y_test": y_test,
    }


df, source = load_weather()

if df is None:
    show_load_error(DATASET)
    st.stop()

# ---------------------------------------------------------------- sidebar ---

st.sidebar.header("Settings")

use_apparent = st.sidebar.checkbox(
    "Include apparent temperature",
    value=True,
    help=(
        "Apparent temperature is derived from temperature, humidity and wind "
        "speed. Leaving it in inflates every score because the model is partly "
        "reconstructing its own input. Uncheck to see the honest result."
    ),
)

n_estimators = st.sidebar.slider(
    "Random Forest trees", min_value=10, max_value=200, value=50, step=10
)

st.sidebar.caption(f"Data source: {source}")

# ------------------------------------------------------------------ intro ---

st.write(
    f"This page works from **{len(df):,} hourly observations** spanning "
    f"{df['Year'].min()} to {df['Year'].max()}. The target is temperature in "
    "degrees Celsius; the features are the other instrument readings taken at "
    "the same hour."
)

if use_apparent:
    st.warning(
        "**Apparent temperature is switched on.** It is calculated from "
        "temperature, humidity and wind speed, so using it as a feature is "
        "target leakage. Every model below reports an R2 above 0.99 for that "
        "reason, not because the weather is easy to predict. Uncheck it in the "
        "sidebar to see the realistic figure."
    )
else:
    st.success(
        "**Apparent temperature is switched off.** These are the honest scores: "
        "the model only sees measurements that are not derived from the target."
    )

# ------------------------------------------------------------------- tabs ---

tab_overview, tab_models, tab_analysis = st.tabs(
    ["Overview", "Model comparison", "Data analysis"]
)

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", f"{len(df):,}")
    c2.metric("Mean temperature", f"{df['Temperature (C)'].mean():.1f} C")
    c3.metric("Coldest hour", f"{df['Temperature (C)'].min():.1f} C")
    c4.metric("Warmest hour", f"{df['Temperature (C)'].max():.1f} C")

    st.divider()

    st.subheader("Temperature over time")
    st.write(
        "Hourly readings are noisy at this scale, so the chart plots the daily "
        "mean. The seasonal cycle dominates, as expected."
    )

    daily = (
        df.set_index("timestamp")["Temperature (C)"].resample("D").mean().reset_index()
    )

    fig = px.line(daily, x="timestamp", y="Temperature (C)")
    fig.update_traces(line=dict(width=1))
    fig.update_layout(
        height=380,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title=None,
        yaxis_title="Daily mean temperature (C)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Distribution")
    st.write(
        "Temperature is close to normal with a slight left tail, which is what "
        "lets a linear model do well on this dataset."
    )

    fig = px.histogram(df, x="Temperature (C)", nbins=80)
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        yaxis_title="Hours",
        xaxis_title="Temperature (C)",
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_models:
    bundle = train_models(df, use_apparent, n_estimators)
    results = bundle["results"]

    st.subheader("Model comparison")
    st.write(
        "Three regressors on an 80/20 split with a fixed seed. RMSE is in "
        "degrees Celsius, so it reads directly as typical prediction error."
    )

    best = results.iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Best model", best["Model"])
    m2.metric("RMSE", f"{best['RMSE (C)']:.3f} C")
    m3.metric("R2", f"{best['R2']:.4f}")

    st.dataframe(
        results.style.format(
            {"MAE (C)": "{:.4f}", "RMSE (C)": "{:.4f}", "R2": "{:.5f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    fig = go.Figure()
    for metric, colour in (("MAE (C)", "#4c78a8"), ("RMSE (C)", "#f58518")):
        fig.add_trace(
            go.Bar(
                name=metric,
                x=results["Model"],
                y=results[metric],
                marker_color=colour,
            )
        )
    fig.update_layout(
        barmode="group",
        height=340,
        margin=dict(l=0, r=0, t=10, b=0),
        yaxis_title="Error (C)",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Predicted against actual")
    st.write(
        "Points on the diagonal are correct predictions. A model that has "
        "learned something useful produces a tight band along it."
    )

    chosen = st.selectbox("Model", results["Model"].tolist())
    model = bundle["models"][chosen]
    pred = model.predict(bundle["X_test"])
    actual = bundle["y_test"].to_numpy()

    sample = min(4000, len(pred))
    idx = np.random.default_rng(0).choice(len(pred), size=sample, replace=False)

    scatter = go.Figure()
    scatter.add_trace(
        go.Scattergl(
            x=actual[idx],
            y=pred[idx],
            mode="markers",
            marker=dict(size=3, opacity=0.35, color="#4c78a8"),
            name="Predictions",
        )
    )
    lo = float(min(actual.min(), pred.min()))
    hi = float(max(actual.max(), pred.max()))
    scatter.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line=dict(dash="dash", color="#888"),
            name="Perfect prediction",
        )
    )
    scatter.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Actual temperature (C)",
        yaxis_title="Predicted temperature (C)",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(scatter, use_container_width=True)

    if "Random Forest" in bundle["models"]:
        st.subheader("What the Random Forest relies on")
        rf = bundle["models"]["Random Forest"]
        importance = pd.DataFrame(
            {"Feature": bundle["features"], "Importance": rf.feature_importances_}
        ).sort_values("Importance", ascending=True)

        fig = px.bar(importance, x="Importance", y="Feature", orientation="h")
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

        if use_apparent:
            st.caption(
                "Apparent temperature dominates, which is the leakage showing "
                "itself. Turn it off and humidity takes the top spot."
            )

    with st.expander("Why the original notebook's conclusion was wrong"):
        st.markdown(
            "The notebook's comparison loop was written as:\n\n"
            "```python\n"
            "for name, model in models.items():\n"
            "    model.fit(x_train, y_train)\n"
            "    y_pred = model.predict(x_test)\n"
            "    print(name, 'mae:', mean_absolute_error(y_test, y_pred))\n"
            "    ...\n"
            "    if mse < best_mse:\n"
            "        best_model = model\n"
            "```\n\n"
            "`mse` and `r2` are never assigned inside the loop, so the first "
            "iteration raises `NameError`. The metrics that did print showed "
            "Random Forest ahead on MAE, MSE and R2, but the written conclusion "
            "below the cell named Linear Regression as the winner.\n\n"
            "The page above trains all three models properly and sorts them by "
            "RMSE, so the ranking shown is the one the data supports."
        )

with tab_analysis:
    st.subheader("Correlation between measurements")
    st.write(
        "Strong relationships between predictors are useful for accuracy but "
        "harmful for interpretation, because the coefficients stop being "
        "individually meaningful."
    )

    corr_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    corr = df[corr_cols + ["Temperature (C)"]].corr(numeric_only=True)

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Temperature by month")
    st.write(
        "The seasonal cycle is the strongest structure in the data, and it "
        "explains why a model given only month and hour would already be useful."
    )

    monthly = (
        df.groupby("Month")["Temperature (C)"].agg(["mean", "min", "max"]).reset_index()
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["Month"],
            y=monthly["max"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["Month"],
            y=monthly["min"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(76,120,168,0.2)",
            name="Min to max",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["Month"],
            y=monthly["mean"],
            mode="lines+markers",
            line=dict(color="#4c78a8", width=3),
            name="Monthly mean",
        )
    )
    fig.update_layout(
        height=360,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(title="Month", tickmode="array", tickvals=list(range(1, 13))),
        yaxis_title="Temperature (C)",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Humidity against temperature")
    st.write(
        "The inverse relationship is visible but loose. Humidity alone explains "
        "only a modest share of temperature variance, which is why it cannot "
        "replace the instrument readings."
    )

    sample = df.sample(min(6000, len(df)), random_state=0)
    fig = px.scatter(
        sample,
        x="Humidity",
        y="Temperature (C)",
        opacity=0.25,
        trendline="ols",
        trendline_color_override="#f58518",
    )
    fig.update_traces(marker=dict(size=3), selector=dict(mode="markers"))
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Data quality")
    st.write(
        "What was cleaned before modelling, and why. Each step matches the "
        "original notebook."
    )
    st.markdown(
        "- **Precip Type** had 517 missing values, filled with the column mode "
        "(rain), which is the majority class at 88 percent.\n"
        "- **24 rows** share a timestamp and temperature but are genuine "
        "separate observations, not duplicates, so they were kept.\n"
        "- **Loud Cover** is zero for every row in this extract and was dropped.\n"
        "- **Daily Summary** is free text describing the same day and was "
        "dropped to avoid leaking the outcome."
    )
