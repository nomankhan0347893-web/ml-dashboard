"""Machine Learning Portfolio Dashboard.

A Streamlit app that hosts one page per machine learning project from the
DevSil mentorship programme. Each page loads its own dataset and trains its own
model at runtime, so the numbers shown are reproducible rather than pasted from
a report.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="ML Portfolio Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Machine Learning Portfolio Dashboard")
st.caption("Noman Khan - DevSil AI and Data Science Mentorship Programme")

st.write(
    "Machine learning projects from the mentorship programme, rebuilt as "
    "interactive pages. Each page loads the dataset it was trained on and "
    "repeats the modelling work from the project notebook, so the numbers are "
    "produced live rather than copied from a report."
)

st.divider()

st.subheader("Projects")

left, right = st.columns(2)

with left:
    with st.container(border=True):
        st.markdown("### TempPredict: Weather Trend Forecasting")
        st.write(
            "Regression on eleven years of hourly weather observations. Compares "
            "linear regression against tree ensembles for predicting temperature, "
            "and shows why one of the input features inflates the reported score."
        )
        st.caption("96,453 hourly records, 2006 to 2016")
        st.page_link("pages/1_TempPredict.py", label="Open TempPredict")

with right:
    with st.container(border=True):
        st.markdown("### More pages in progress")
        st.write(
            "TBM Penetration Rate Prediction and HR Analytics: Employee Attrition "
            "Prediction are being added next. The navigation sidebar updates "
            "automatically as each page is added."
        )

st.divider()

st.subheader("About this dashboard")

st.write(
    "The dashboard is a single Streamlit app with one page per project. No model "
    "artefacts are stored: every model is refitted from its CSV on first load "
    "and cached for the session, so nothing breaks when scikit-learn releases a "
    "new version."
)

st.write(
    "Datasets are read from the source mentorship repository on first use, so "
    "the app stays small and the data has a single source of truth."
)

with st.expander("Running locally"):
    st.code(
        "pip install -r requirements.txt\nstreamlit run app.py",
        language="bash",
    )

with st.expander("Deploying to Streamlit Community Cloud"):
    st.markdown(
        "1. Push this repository to GitHub.\n"
        "2. On share.streamlit.io, create a new app and select the repository.\n"
        "3. Set the main file path to `app.py`.\n"
        "4. Deploy. The first build installs `requirements.txt`.\n\n"
        "No secrets or API keys are required."
    )

st.caption(
    "Source: https://github.com/nomankhan0347893-web/ml-dashboard"
)
