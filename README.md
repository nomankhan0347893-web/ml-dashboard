# Machine Learning Portfolio Dashboard

An interactive Streamlit dashboard collecting the machine learning projects from the DevSil AI and Data Science mentorship programme. Each page loads its project's dataset and repeats the modelling work from the corresponding notebook, so the results are produced live rather than copied from a report.

Live demo: https://ml-predictor-ai.streamlit.app/

## Description

The projects in this dashboard were originally written as Jupyter notebooks. A notebook is a good place to explore a dataset and a poor place to show a result: the reader has to scroll through dozens of cells, and any number they see is a stored output that may no longer match the code above it.

This dashboard turns each notebook into a page with the same analysis and an interface. Every model is refitted from its CSV when the page loads, so the metrics on screen are the metrics the current code produces. Nothing is cached to a pickle file that could drift out of sync with a library upgrade.

## Pages

**TempPredict: Weather Trend Forecasting** works from 96,453 hourly weather observations collected between 2006 and 2016, and compares linear regression, a decision tree, and a random forest for predicting temperature.

The page deliberately exposes a flaw in the original notebook. `Apparent Temperature (C)` was used as a feature, but apparent temperature is computed from temperature, humidity and wind speed, so predicting temperature from it is close to reading the answer off the question. That is why every model in the notebook reports an R-squared above 0.99. A sidebar toggle removes the feature and shows the honest score.

**TBM Penetration Rate Prediction** classifies tunnel boring machine penetration rate from operational telemetry: advance time, torque, thrust, boring energy and related readings. The original notebook fed `Sr` and `Stroke No.` to the classifiers as features. Those are row counters, so the model could learn the order the log was recorded rather than the physics. A toggle includes or excludes them, and the difference is visible.

The notebook also claims 97 percent accuracy for the final SVM. Its own printed output shows 0.9085. The page computes the figure live instead of repeating the claim.

**HR Analytics: Employee Attrition Prediction** works on 1,470 employee records from the IBM HR dataset. Attrition is about 16 percent of the data, so a model that predicts "stays" for every employee scores 84 percent accuracy and catches nobody who leaves. The page leads with recall and PR-AUC rather than accuracy, and shows the threshold trade-off explicitly.

Constant columns and the employee identifier are dropped here. Both were left in the original notebook.

## Tech Stack

- Streamlit for the interface and page routing
- scikit-learn for the models
- pandas and NumPy for data handling
- Plotly for the charts
- statsmodels for the ordinary-least-squares trendline

## Getting Started

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

Open http://localhost:8501.

The first page load downloads its CSV from the mentorship repository, which takes a few seconds. Downloads are cached for 24 hours. If you would rather avoid the network call, create a `data/` folder next to `app.py` and place the CSV inside it; the loader checks there first.

## Project Structure

```
ml-dashboard/
├── app.py                      Landing page
├── utils.py                    Dataset loading, with local and remote paths
├── pages/
│   ├── 1_TempPredict.py        Weather trend forecasting
│   ├── 2_TBM_Penetration.py    Tunnel boring machine penetration rate
│   └── 3_HR_Attrition.py       Employee attrition
├── requirements.txt
├── .gitignore
└── README.md
```

Streamlit treats every file in `pages/` as a page and builds the sidebar navigation from the filenames. Adding a project means adding one file there.

## How the data loading works

The datasets are large CSVs that already live in the mentorship repository, so this repository does not duplicate them. `utils.load_csv` looks for a local copy in `data/` first, and falls back to downloading from:

```
https://raw.githubusercontent.com/nomankhan0347893-web/mentorship-program-devsil/main/<filename>
```

The download is wrapped in `st.cache_data` with a 24-hour lifetime, so a page revisit does not re-fetch. A failed download renders a clear error rather than a traceback.

## A note on the corrections

Each page has a "Notes on the notebook" section describing what was changed and why. The notebooks were coursework, written to be completed rather than to be defended, and three of them contain errors that would matter to anyone reading the results seriously:

- The TempPredict comparison loop referenced `mse` and `r2` without assigning them, so it would raise `NameError` on the first iteration. Its written conclusion also contradicts the metrics it printed.
- The TBM notebook reports 97 percent accuracy where its own output shows 0.9085, and its introduction describes a renewable energy project rather than tunnelling.
- The HR notebook left constant columns and a row identifier in the feature set, and reported accuracy as the headline metric on a 16 percent positive class.

Showing the correction is more useful than hiding it, so each page states the change in the open.

## Limitations

The dashboard is a demonstration of the analysis, not a production service. Every page trains on its full dataset each session, which is fine at these sizes but would not scale to a much larger file.

The remote dataset dependency means the app needs network access on first load. If the mentorship repository is renamed or made private, the loader breaks until the path in `utils.py` is updated.

## Author

Noman Khan
GitHub: https://github.com/nomankhan0347893-web

## License

MIT License. See [LICENSE](LICENSE).