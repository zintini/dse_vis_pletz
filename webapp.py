import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from data import Data
from utils import Visualizer, Summary


loader = Data()
df = loader.load_myocardial_data()
visualizer = Visualizer()

app = Dash(__name__, assets_folder=".", assets_url_path="/assets")
server = app.server



column_options = [{"label": str(column), "value": column} for column in df.columns] if df is not None else []
numeric_columns = df.select_dtypes(include="number").columns.tolist() if df is not None else []
binary_columns = (
    [column for column in df.columns if visualizer.is_binary(df[column])]
    if df is not None
    else []
)
age_values = (
    pd.to_numeric(df["AGE"], errors="coerce").dropna()
    if df is not None and "AGE" in df.columns
    else pd.Series(dtype="float64")
)
age_min = int(age_values.min()) if not age_values.empty else 0
age_max = int(age_values.max()) if not age_values.empty else 100
age_marks = {
    age: str(age)
    for age in range(age_min, age_max + 1, max(1, (age_max - age_min) // 5))
}
age_marks[age_max] = str(age_max)

relationship_x = (
    "AGE" if "AGE" in numeric_columns else numeric_columns[0] if numeric_columns else None
)
relationship_y_candidates = [
    column for column in numeric_columns if column != relationship_x
]
relationship_y = (
    "K_BLOOD"
    if "K_BLOOD" in relationship_y_candidates
    else relationship_y_candidates[0]
    if relationship_y_candidates
    else None
)
relationship_color = "FIBR_JELUD" if "FIBR_JELUD" in binary_columns else "__none__"

patient_count = len(df) if df is not None else 0
variable_count = df.shape[1] if df is not None else 0
feature_count = loader.X.shape[1] if df is not None else 0
target_count = loader.y.shape[1] if df is not None else 0
missing_value_count = int(df.isna().sum().sum()) if df is not None else 0
missing_value_percentage = (
    100 * missing_value_count / df.size if df is not None and df.size else 0
)
mortality_values = (
    pd.to_numeric(df["LET_IS"], errors="coerce").dropna()
    if df is not None and "LET_IS" in df.columns
    else pd.Series(dtype="float64")
)
mortality_rate = mortality_values.ne(0).mean() if not mortality_values.empty else 0
overview_figures = visualizer.overview(df) if df is not None else {}
overview_chart_summaries = Summary.overview_summaries(df) if df is not None else {}
initial_hypothesis1 = visualizer.hypothesis1(df) if df is not None else go.Figure()
initial_hypothesis3 = visualizer.hypothesis3(df) if df is not None else go.Figure()

app.layout = html.Div(
    [
        html.Header([
            html.H1("Myocardial Infarctions Analytics"),
            html.P("Pletz Martina", className="page-intro-name"), 
            html.P("Visualization Exercise, 2026", className="page-intro"), 
            html.P("Data Science and Engineering, University of Applied Sciences Upper Austria", className="page-intro"), 
        ],
            className="page-header",
        ),
        dcc.Tabs(
            id="app-tabs",
            value="home",
            vertical=False,
            parent_className="app-tabs-shell",
            className="app-tabs-list",
            content_className="app-tab-content",
            children=[
                dcc.Tab(
                    label="Home",
                    value="home",
                    className="top-tab",
                    selected_className="top-tab--selected",
                    children=[
                        html.H2("Myocardial Infarction Overview"),
                        html.H3("Summary Statistics"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Div("Patients", className="metric-label"),
                                        html.Div(
                                            f"{patient_count:,}" if df is not None else "—",
                                            className="metric-value",
                                        ),
                                    ],
                                    className="metric-card",
                                ),
                                html.Div(
                                    [
                                        html.Div("Variables", className="metric-label"),
                                        html.Div(
                                            f"{variable_count:,}" if df is not None else "—",
                                            className="metric-value",
                                        ),
                                    ],
                                    className="metric-card",
                                ),
                                html.Div(
                                    [
                                        html.Div("Features", className="metric-label"),
                                        html.Div(
                                            f"{feature_count:,}"
                                            if df is not None
                                            else "—",
                                            className="metric-value",
                                        ),
                                    ],
                                    className="metric-card",
                                ),
                                html.Div(
                                    [
                                        html.Div("Missing values", className="metric-label"),
                                        html.Div(
                                            (
                                                f"{missing_value_count:,}"
                                                if df is not None
                                                else "—"
                                            ),
                                            className="metric-value",
                                        ),
                                    ],
                                    className="metric-card",
                                ),
                            ],
                            className="metric-grid",
                        ),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Div("Target variables", className="metric-label"),
                                        html.Div(
                                            f"{target_count:,}" if df is not None else "—",
                                            className="metric-value",
                                        ),
                                    ],
                                    className="metric-card",
                                ),
                                html.Div(
                                    [
                                        html.Div("Mortality rate", className="metric-label"),
                                        html.Div(
                                            f"{mortality_rate:.1%}"
                                            if df is not None and "LET_IS" in df.columns
                                            else "—",
                                            className="metric-value",
                                        ),
                                    ],
                                    className="metric-card",
                                ),
                                html.Div(
                                    [
                                        html.Div(
                                            "Missing values (%)",
                                            className="metric-label",
                                        ),
                                        html.Div(
                                            f"{missing_value_percentage:.1f}%"
                                            if df is not None
                                            else "—",
                                            className="metric-value",
                                        ),
                                    ],
                                    className="metric-card",
                                ),
                            ],
                            className="metric-grid metric-grid--secondary",
                        ),
                        html.H3("Dataset Distributions"),
                        html.Div(
                            [
                                html.Figure(
                                    [
                                        dcc.Graph(
                                            figure=overview_figures["age"],
                                            config={"displayModeBar": False},
                                        ),
                                        Summary.chart_summary(overview_chart_summaries["age"]),
                                    ],
                                    className="chart-card",
                                ),
                                html.Figure(
                                    [
                                        dcc.Graph(
                                            figure=overview_figures["sex"],
                                            config={"displayModeBar": False},
                                        ),
                                        Summary.chart_summary(overview_chart_summaries["sex"]),
                                    ],
                                    className="chart-card",
                                ),
                                html.Figure(
                                    [
                                        dcc.Graph(
                                            figure=overview_figures["mortality"],
                                            config={"displayModeBar": False},
                                        ),
                                        Summary.chart_summary(overview_chart_summaries["mortality"]),
                                    ],
                                    className="chart-card",
                                ),
                                html.Figure(
                                    [
                                        dcc.Graph(
                                            figure=overview_figures["missing"],
                                            config={"displayModeBar": False},
                                        ),
                                        Summary.chart_summary(overview_chart_summaries["missing"]),
                                    ],
                                    className="chart-card",
                                ),
                            ]
                            if df is not None
                            else html.Div("No data."),
                            className="overview-grid",
                        ),
                        dcc.Markdown(
                            f"""
                            ### Purpose and how to explore

                            **Audience:** Students and researchers exploring a clinical dataset for learning and analysis purposes. The purpose is NOT clinical decision-making.

                            **Core question:** How do patient characteristics and measurements vary with recorded myocardial-infarction complications in this case?
                            
                            **Dataset size and preparation:** The UCI dataset is already small enough for this app (currently {patient_count:,} patient records and {variable_count:,} variables), so it is used without subsampling. No imputation is applied; each analysis omits records missing its required values. The analyses are descriptive, not evidence of causation or a clinical prediction tool.
                            
                            **Limitations:** The Dataset is small and may not be representative of all patients. Missing values are present, and the dataset may contain biases. The analyses are exploratory and should not be used for clinical decision-making.
                            """
                        ), 
                        html.H3("Dataset Description"),
                        dcc.Markdown(Data.get_dataset_description(loader)),
                        html.H3("Original Data"),
                        html.Details(
                            [
                                html.Summary("Show original data"),
                                (
                                    Summary.dataframe_table(df)
                                    if df is not None
                                    else html.Div("No data.")
                                ),
                            ]
                        ),
                    ],
                ),
                dcc.Tab(
                    label="Data Describer",
                    value="data-describer",
                    className="top-tab",
                    selected_className="top-tab--selected",
                    children=[
                        html.H2("Data Describer"),
                        html.P(
                            "Choose a column to view its description, numerical statistics, "
                            "and visualizations."
                        ),
                        dcc.Dropdown(
                            id="selected-column",
                            options=column_options,
                            value=df.columns[0] if df is not None and len(df.columns) else None,
                            clearable=False,
                        ),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.H3("Column details"),
                                        html.H4("Description"),
                                        html.Div(id="column-description"),
                                        html.H4("Numerical statistics"),
                                        html.Div(id="descriptive-stats"),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.H3("Figures"),
                                        html.H4("Boxplot"),
                                        html.Div(id="boxplot-results"),
                                        html.H4("Distribution"),
                                        html.Div(id="distribution-results"),
                                    ]
                                ),
                            ],
                            style={
                                "display": "grid",
                                "gridTemplateColumns": "repeat(auto-fit, minmax(320px, 1fr))",
                                "gap": "1.5rem",
                                "alignItems": "start",
                                "marginTop": "1.5rem",
                            },
                        ),
                    ],
                ),
                dcc.Tab(
                    label="Missing Values",
                    value="missing-values",
                    className="top-tab",
                    selected_className="top-tab--selected",
                    children=[
                        html.H2("Missing Values"),
                        html.P(
                            "Each mark indicates a missing value. Select columns to focus the "
                            "matrix; leave the selection empty to view all columns."
                        ),
                        dcc.Dropdown(
                            id="missing-columns",
                            options=column_options,
                            value=[],
                            multi=True,
                            placeholder="Select columns (optional)",
                        ),
                        html.Figure(
                            [
                                dcc.Graph(
                                    id="missing-values-figure",
                                    figure=Summary.missingness_figure(df, []) if df is not None else go.Figure(),
                                ),
                                html.Figcaption(
                                    Summary.missingness_figure(df, []) if df is not None else "No data.",
                                    id="missing-values-summary",
                                    className="chart-summary",
                                ),
                            ],
                            className="chart-card",
                        ),
                    ],
                ),
                dcc.Tab(
                    label="Correlation",
                    value="correlation",
                    className="top-tab",
                    selected_className="top-tab--selected",
                    children=[
                        html.H2("Correlation"),
                        html.P(
                            "Pearson correlations summarize linear associations between "
                            "selected numeric variables; they do not imply causation."
                        ),
                        dcc.Dropdown(
                            id="correlation-columns",
                            options=[{"label": column, "value": column} for column in numeric_columns],
                            value=[],
                            multi=True,
                            placeholder="Select numeric columns (optional)",
                        ),
                        html.Div(id="correlation-results"),
                    ],
                ),
                dcc.Tab(
                    label="Relationship Explorer",
                    value="relationship-explorer",
                    className="top-tab",
                    selected_className="top-tab--selected",
                    children=[
                        html.H2("Relationship Explorer"),
                        html.P(
                            "Choose two numeric variables and optionally color cases by a "
                            "binary variable. Hover over a point to inspect its row and context. "
                            "Associations are descriptive and do not imply causation."
                        ),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("X variable"),
                                        dcc.Dropdown(
                                            id="relationship-x",
                                            options=[
                                                {"label": column, "value": column}
                                                for column in numeric_columns
                                            ],
                                            value=relationship_x,
                                            clearable=False,
                                        ),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.Label("Y variable"),
                                        dcc.Dropdown(
                                            id="relationship-y",
                                            options=[
                                                {"label": column, "value": column}
                                                for column in numeric_columns
                                            ],
                                            value=relationship_y,
                                            clearable=False,
                                        ),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.Label("Color by"),
                                        dcc.Dropdown(
                                            id="relationship-color",
                                            options=[
                                                {"label": "No color", "value": "__none__"},
                                                *[
                                                    {"label": column, "value": column}
                                                    for column in binary_columns
                                                ],
                                            ],
                                            value=relationship_color,
                                            clearable=False,
                                        ),
                                    ]
                                ),
                            ],
                            style={
                                "display": "grid",
                                "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))",
                                "gap": "1rem",
                            },
                        ),
                        html.Figure(
                            [
                                dcc.Graph(id="relationship-figure"),
                                html.Figcaption(
                                    id="relationship-summary",
                                    className="chart-summary",
                                ),
                            ],
                            className="chart-card",
                        ),
                    ],
                ),
                dcc.Tab(
                    label="Hypothesis",
                    value="hypotheses",
                    className="top-tab",
                    selected_className="top-tab--selected",
                    children=[
                        html.H2("Hypotheses"),
                        html.H3("Hypothesis 1"),
                        dcc.Markdown("**Does mortality vary among patients by arrival time, sex, and age?**"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("Sex"),
                                        dcc.Dropdown(
                                            id="hypothesis-1-sex",
                                            options=[
                                                {"label": "All", "value": "all"},
                                                {"label": "Female", "value": 0},
                                                {"label": "Male", "value": 1},
                                            ],
                                            value="all",
                                            clearable=False,
                                            disabled=df is None or "SEX" not in df.columns,
                                        ),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.Label("Age range"),
                                        dcc.RangeSlider(
                                            id="hypothesis-1-age",
                                            className="age-range-slider",
                                            min=age_min,
                                            max=age_max,
                                            step=1,
                                            value=[age_min, age_max],
                                            marks=age_marks,
                                            tooltip={"placement": "bottom", "always_visible": True},
                                            disabled=df is None or "AGE" not in df.columns,
                                        ),
                                    ],
                                    style={"padding": "1rem 0.5rem 0"},
                                ),
                            ],
                            style={
                                "display": "grid",
                                "gridTemplateColumns": "minmax(180px, 1fr) minmax(280px, 2fr)",
                                "gap": "1.5rem",
                                "alignItems": "center",
                            },
                        ),
                        html.Figure(
                            [
                                dcc.Graph(
                                    id="hypothesis-1-figure",
                                    figure=initial_hypothesis1,
                                ),
                                html.Figcaption(
                                    Summary.mortality_chart_summary(
                                        initial_hypothesis1, "all", [age_min, age_max]
                                    ) if df is not None else "No data.",
                                    id="hypothesis-1-summary",
                                    className="chart-summary",
                                ),
                            ],
                            className="chart-card",
                        ),
                        dcc.Markdown(
                            "Each bar shows the observed mortality rate for an arrival-time "
                            "group; error bars show 95% Wilson confidence intervals and "
                            "labels give group sizes. The sex and age controls filter the "
                            "patients included. These are descriptive associations, not "
                            "evidence that arrival time causes mortality; selection and "
                            "survivor bias may affect the pattern."
                        ),
                        
                        html.H3("Hypothesis 2"),
                        dcc.Markdown("**How does recorded arrhythmia prevalence differ by sex and MI location?**"),
                        html.Figure(
                            [
                                dcc.Graph(
                                    id="hypothesis-2-figure",
                                    figure=(
                                        visualizer.hypothesis2(df)
                                        if df is not None
                                        else go.Figure()
                                    ),
                                ),
                                Summary.chart_summary(
                                    "Grouped bars compare recorded atrial and ventricular "
                                    "fibrillation prevalence by sex across anterior, inferior, "
                                    "and lateral MI locations. Hover provides event counts and "
                                    "the number of patients with known outcomes."
                                ),
                            ],
                            className="chart-card",
                        ),
                        dcc.Markdown("Each panel represents an MI location. The x-axis is sex; grouped bars show the recorded outcomes FIBR_PREDS (atrial fibrillation) and FIBR_JELUD (ventricular fibrillation); the y-axis is the percentage of eligible patients with each outcome. Hover to see the event count and denominator. Patients without the selected MI-location indicator or with missing sex/outcome values are excluded. This is a descriptive comparison of prevalence; it does not test mediation or establish causation."),

                        html.H3("Hypothesis 3"),
                        dcc.Markdown("**How do sodium and potassium measurements vary with recorded ventricular fibrillation status?**"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("Outcome"),
                                        dcc.Dropdown(
                                            id="hypothesis-3-outcome",
                                            options=[
                                                {"label": "Both outcomes", "value": "both"},
                                                {"label": "VF", "value": "vf"},
                                                {"label": "No VF", "value": "no_vf"},
                                            ],
                                            value="both",
                                            clearable=False,
                                        ),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.Label("Layers"),
                                        dcc.Checklist(
                                            id="hypothesis-3-views",
                                            options=[
                                                {"label": "Density contours", "value": "density"},
                                                {"label": "Patient points", "value": "points"},
                                            ],
                                            value=["density", "points"],
                                            inline=True,
                                        ),
                                    ]
                                ),
                            ],
                            style={
                                "display": "grid",
                                "gridTemplateColumns": "minmax(180px, 1fr) minmax(280px, 2fr)",
                                "gap": "1.5rem",
                                "alignItems": "center",
                            },
                        ),
                        html.Figure(
                            [
                                dcc.Graph(
                                    id="hypothesis-3-figure",
                                    figure=initial_hypothesis3,
                                ),
                                html.Figcaption(
                                    Summary.hypothesis3_summary(df, "both", ["density", "points"])
                                    if df is not None else "No data.",
                                    id="hypothesis-3-summary",
                                    className="chart-summary",
                                ),
                            ],
                            className="chart-card",
                        ),
                        dcc.Markdown("With **Both outcomes** selected, the 2D contours show the pooled distribution of patients with non-missing sodium, potassium, and VF status; they are not separate densities for each outcome. Blue circles indicate recorded No VF cases and red Xs indicate recorded VF cases. Selecting VF or No VF filters both the contours and points to that group. These plots describe observed measurements only: they do not estimate risk or establish prediction or causation, and no predictive model is fit."),
                    ],
                ),
            ],
        ),
    ],
    className="dashboard",
)


@app.callback(
    Output("column-description", "children"),
    Output("descriptive-stats", "children"),
    Input("selected-column", "value"),
)
def update_column_details(selected_column: str | None):
    if df is None or selected_column is None:
        return html.Div("No data."), html.Div("No data.")

    description = loader.get_variable_descs(selected_column)
    description_table = (
        Summary.dataframe_table(description.to_frame("Value").rename_axis("Property").reset_index())
        if description is not None
        else html.Div("No column information available.")
    )

    series = df[selected_column]
    if not pd.api.types.is_numeric_dtype(series) or visualizer.is_binary(series):
        stats_table = html.Div(
            "Statistics are only available for non-binary numeric columns."
        )
    else:
        stats = series.describe().to_frame("Value")
        stats.loc["Missing values"] = series.isna().sum()
        stats_table = Summary.dataframe_table(stats.rename_axis("Statistic"), include_index=True)

    return description_table, stats_table


@app.callback(
    Output("boxplot-results", "children"),
    Output("distribution-results", "children"),
    Input("selected-column", "value"),
)
def update_column_figures(selected_column: str | None):
    if df is None or selected_column is None:
        message = html.Div("Select a column to display its figures.")
        return message, message

    series = df[selected_column]
    if not pd.api.types.is_numeric_dtype(series) or visualizer.is_binary(series):
        boxplot = html.Div("Boxplots are available for non-binary numeric columns.")
    else:
        numeric_values = pd.to_numeric(series, errors="coerce").dropna()
        boxplot = html.Figure(
            [
                dcc.Graph(figure=visualizer.plot_boxplot(df, [selected_column])[0]),
                Summary.chart_summary(
                    f"Boxplot of {selected_column}: median "
                    f"{numeric_values.median():g}; the middle half of values spans "
                    f"{numeric_values.quantile(0.25):g} to "
                    f"{numeric_values.quantile(0.75):g}."
                ),
            ],
            className="chart-card",
        )

    observed = series.dropna()
    if observed.empty:
        distribution_text = f"No recorded values are available for {selected_column}."
    elif pd.api.types.is_numeric_dtype(series):
        numeric_values = pd.to_numeric(observed, errors="coerce").dropna()
        distribution_text = (
            f"Distribution of {selected_column} for {len(numeric_values):,} "
            f"recorded values; median {numeric_values.median():g}, range "
            f"{numeric_values.min():g} to {numeric_values.max():g}."
        )
    else:
        counts = observed.value_counts()
        distribution_text = (
            f"Counts for {selected_column}; the most frequent value is "
            f"{counts.index[0]} ({counts.iloc[0]:,} of {len(observed):,})."
        )
    distribution = html.Figure(
        [
            dcc.Graph(figure=visualizer.plot_distribution(df, selected_column)),
            Summary.chart_summary(distribution_text),
        ],
        className="chart-card",
    )
    return boxplot, distribution


@app.callback(
    Output("missing-values-figure", "figure"),
    Output("missing-values-summary", "children"),
    Input("missing-columns", "value"),
)
def update_missing_values(selected_columns: list[str] | None):
    if df is None:
        return go.Figure(), "No data."
    return (
        Summary.missingness_figure(df, selected_columns),
        Summary.missingness_summary(df, selected_columns),
    )


@app.callback(
    Output("correlation-results", "children"),
    Input("correlation-columns", "value"),
)
def update_correlation(selected_columns: list[str] | None):
    if df is None:
        return html.Div("No data.")
    columns = selected_columns or []
    numeric = (
        df[columns].select_dtypes(include="number")
        if columns
        else df.select_dtypes(include="number")
    )
    if numeric.empty or numeric.shape[1] == 0:
        return html.Div("No numeric columns are available for correlation.")
    correlations = numeric.corr()
    pairs = correlations.where(
        pd.DataFrame(
            np.triu(np.ones(correlations.shape), k=1).astype(bool),
            index=correlations.index,
            columns=correlations.columns,
        )
    ).stack()
    if pairs.empty:
        summary = (
            "No pairwise correlations can be computed for the selected numeric variables."
            if numeric.shape[1] > 1
            else "Correlation heatmap for one numeric variable; pairwise correlation "
            "requires at least two variables."
        )
    else:
        strongest_pair = pairs.abs().idxmax()
        coefficient = float(pairs.loc[strongest_pair])
        direction = "positive" if coefficient > 0 else "negative"
        summary = (
            f"Pearson correlation heatmap for {numeric.shape[1]} numeric variables. "
            f"The strongest pairwise linear association is between {strongest_pair[0]} "
            f"and {strongest_pair[1]} (r={coefficient:.2f}, {direction}); "
            "correlation does not imply causation."
        )
    return html.Figure(
        [
            dcc.Graph(figure=visualizer.plot_correlation(df, columns)),
            Summary.chart_summary(summary),
        ],
        className="chart-card",
    )


@app.callback(
    Output("hypothesis-1-figure", "figure"),
    Output("hypothesis-1-summary", "children"),
    Input("hypothesis-1-sex", "value"),
    Input("hypothesis-1-age", "value"),
)
def update_hypothesis1(sex_value: int | str | None, age_range: list[float] | None):
    if df is None:
        return go.Figure(), "No data."
    sex = None if sex_value in (None, "all") else int(sex_value)
    selected_age_range = age_range if "AGE" in df.columns else None
    figure = visualizer.hypothesis1(df, sex=sex, age_range=selected_age_range)
    return figure, Summary.mortality_chart_summary(figure, sex_value, selected_age_range)


@app.callback(
    Output("hypothesis-3-figure", "figure"),
    Output("hypothesis-3-summary", "children"),
    Input("hypothesis-3-outcome", "value"),
    Input("hypothesis-3-views", "value"),
)
def update_hypothesis3(outcome: str, views: list[str] | None):
    if df is None:
        return go.Figure(), "No data."
    return (
        visualizer.hypothesis3(df, outcome=outcome, views=views),
        Summary.hypothesis3_summary(df, outcome, views),
    )


@app.callback(
    Output("relationship-figure", "figure"),
    Output("relationship-summary", "children"),
    Input("relationship-x", "value"),
    Input("relationship-y", "value"),
    Input("relationship-color", "value"),
)
def update_relationship(
    x_column: str | None,
    y_column: str | None,
    color_column: str | None,
):
    if df is None or x_column is None or y_column is None:
        return go.Figure(), "Choose two variables to display the relationship."
    selected_color = None if color_column == "__none__" else color_column
    figure = visualizer.relationship_explorer(
        df,
        x_column=x_column,
        y_column=y_column,
        color_column=selected_color,
    )
    data = df[[x_column, y_column]].dropna()
    correlation = data[x_column].corr(data[y_column]) if len(data) > 1 else float("nan")
    color_text = (
        f" Color distinguishes {selected_color}." if selected_color is not None else ""
    )
    if pd.isna(correlation):
        relationship_text = (
            f"Scatter plot comparing {x_column} and {y_column} for "
            f"{len(data):,} records with both values.{color_text}"
        )
    else:
        relationship_text = (
            f"Scatter plot comparing {x_column} and {y_column} for "
            f"{len(data):,} records with both values. Their Pearson correlation "
            f"is r={correlation:.2f}; this summarizes linear association only "
            f"and does not imply causation.{color_text}"
        )
    return figure, relationship_text


if __name__ == "__main__":
    app.run(debug=True)