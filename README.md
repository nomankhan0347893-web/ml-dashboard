# Machine Learning Portfolio Dashboard

An interactive Streamlit dashboard collecting the machine learning projects from the DevSil AI and Data Science mentorship programme. Each page loads its project's dataset and repeats the modelling work from the corresponding notebook, so the results are produced live rather than copied from a report.

Live demo: https://YOUR-APP-NAME.streamlit.app

## Description

The projects in this dashboard were originally written as Jupyter notebooks. A notebook is a good place to explore a dataset and a poor place to show a result: the reader has to scroll through dozens of cells, and any number they see is a stored output that may no longer match the code above it.

This dashboard turns each notebook into a page with the same analysis and an interface. Every model is refitted from its CSV when the page loads, so the metrics on screen are the metrics the current code produces. Nothing is cached to a pickle file that could drift out of sync with a library upgrade.

## Pages

**TempPredict: Weather Trend Forecasting** is the first page. It works from 96,453 hourly weather observations collected between 2006 and 2016, and compares linear regression, a decision tree, and a random forest for predicting temperature.

The page deliberately exposes a flaw in the original notebook. `Apparent Temperature (C)` was used as a feature, but apparent temperature is computed from temperature, humidity and wind speed, so predicting temperature from it is close to reading the answer off the question. That is why every model in the notebook reports an R-squared above 0.99. A sidebar toggle removes the feature and shows the honest score.

TBM Penetration Rate Prediction and HR Analytics: Employee Attrition Prediction are being added next.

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

The first page load downloads `weatherHistory.csv` from the mentorship repository, which takes a few seconds. The download is cached for 24 hours. If you would rather avoid the network call, create a `data/` folder next to `app.py` and place the CSV inside it; the loader checks there first.

## Project Structure

```
ml-dashboard/
├── app.py                      Landing page
├── utils.py                    Dataset loading, with local and remote paths
├── pages/
│   └── 1_TempPredict.py        Weather trend forecasting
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

## Deploying

1. Push this repository to GitHub.
2. On share.streamlit.io, create a new app and select the repository.
3. Set the main file path to `app.py`.
4. Deploy.

The free tier requires a public repository. No secrets or API keys are needed.

## Limitations

The dashboard is a demonstration of the analysis, not a production forecasting service. The TempPredict page trains on the full dataset each session, which is fine at this size but would not scale to a much larger file.

The remote dataset dependency means the app needs network access on first load. If the mentorship repository is renamed or made private, the loader breaks until the path in `utils.py` is updated.

## Author

Noman Khan
GitHub: https://github.com/nomankhan0347893-web

## License

MIT License. See [LICENSE](LICENSE).
