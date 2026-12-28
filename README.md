# README

*Name*: Pletz Martina

*Student Number*: 2510595006

*Date*: 28.12.2026

*Python Version*: 3.12

## Setup and usage

Install the project dependencies:

`python -m pip install -r requirements.txt`

**Internet access is required at startup:** the app fetches the public Myocardial Infarction Complications dataset from the UCI Machine Learning Repository each time it launches; the dataset is not bundled locally. The source dataset currently loads 1,700 patient records and 123 variables; it is already small enough for this project, so no subsampling or row reduction is applied. Missing values are not imputed; plots omit records missing the variables required for that analysis.

Start the application from the project directory:

`python .\webapp.py`

Then open `http://127.0.0.1:8050/` in a browser.

## Architecture

The application is a single-process Dash web app. At startup, it fetches the UCI dataset and combines its feature and target tables into a pandas DataFrame. The app builds its pages and charts from that in-memory data. User selections are handled by Dash callbacks, which call the analysis and visualization helpers and return updated figures and summaries to the browser. The app does not use a database or fit predictive models.

| File | Responsibility |
|---|---|
| `webapp.py` | Application main: entry point and presentation layer. Creates the Dash tabs, controls, tables, and chart layout; callbacks respond to selections and refresh relevant content. |
| `data.py` | Retrieves dataset 579 through `ucimlrepo`, combines features and targets, and provides access to the repository's variable descriptions and metadata. |
| `utils.py` | Analysis and visualization helpers. `Visualizer` creates Plotly charts, `Summary` builds tables and chart summaries, and `Preprocessor` contains reusable data-inspection and preprocessing operations.  |
| `style.css` | Dash asset stylesheet for the page layout, chart captions, controls, and responsive styling. |
| `requirements.txt` | Pinned Python dependencies used by the app. |
