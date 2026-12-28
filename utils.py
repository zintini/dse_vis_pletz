from dash import html, dash_table, dcc
import missingno as msno
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

class Preprocessor:
    def plot_missingness(self, df:pd.DataFrame, columns:list=None) -> None:
        """Plot a missingness matrix for the given DataFrame.

        Args:
            df (pd.DataFrame): Input Data
            columns (list, optional): List of columns to include. Defaults to None.
        """
        data = df[columns] if columns else df
        msno.matrix(data)
        plt.title("Missingness Matrix")
        plt.show()

    def impute_missing(self, df:pd.DataFrame, strategy:str="mean", columns:list=None) -> pd.DataFrame:
        """Impute missing values in the given columns. 

        Args:
            df (pd.DataFrame): Input Data
            strategy (str, optional): "mean", "median" or "mode". Defaults to "mean".
            columns (list, optional): List of columns to impute. Defaults to None.

        Returns:
            pd.DataFrame: DataFrame with the imputed values.
        """
        data = df.copy()
        cols = columns if columns else data.columns

        for col in cols:
            if strategy == "mean":
                value = data[col].mean()
            elif strategy == "median":
                value = data[col].median()
            elif strategy == "most frequent":
                mode_vals = data[col].mode(dropna=True)
                if not mode_vals.empty:
                    value = mode_vals.iloc[0]
            else:
                raise ValueError("Choose either 'mean', 'median' or 'mode' as strategy.")
            
            data[col] = data[col].fillna(value)

        return data
    
    def describe_data(self, df:pd.DataFrame, columns:list=None) -> pd.DataFrame:
        """Generate descriptive statistics for the given columns.

        Args:
            df (pd.DataFrame): Input data.
            columns (list, optional): List of columns to describe. Defaults to None.

        Returns:
            pd.DataFrame: Summary statistics.
        """
        data = df[columns] if columns else df
        return data.describe()
    
    def detect_outlier(self, df:pd.DataFrame, columns:list=None) -> pd.DataFrame:
        """Detect outliers for the given columss.

        Args:
            df (pd.DataFrame): Input data.
            columns (list, optional): List of columns to detect outliers in. Defaults to None.

        Returns:
            pd.DataFrame: Outlier DataFrame.
        """
        data = df[columns] if columns else df.select_dtypes(include=np.number)
        outlier_mask = pd.DataFrame(False, index=df.index, columns=data.columns)

        for col in data.columns:
            q1 = data[col].quantile(0.25)
            q3 = data[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask[col] = (data[col] < lower) | (data[col] > upper)

        return outlier_mask


class Summary:
    def dataframe_table(dataframe: pd.DataFrame, include_index: bool = False) -> dash_table.DataTable:
        display_data = dataframe.reset_index() if include_index else dataframe
        return dash_table.DataTable(
            data=display_data.to_dict("records"),
            columns=[{"name": str(column), "id": str(column)} for column in display_data.columns],
            page_size=20,
            sort_action="native",
            filter_action="native",
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "left", "padding": "0.5rem", "minWidth": "8rem"},
            style_header={"fontWeight": "bold"},
        )



    def chart_summary(text: str) -> html.Figcaption:
        return html.Figcaption(text, className="chart-summary")


    def overview_summaries(dataframe: pd.DataFrame) -> dict[str, str]:
        ages = pd.to_numeric(dataframe["AGE"], errors="coerce").dropna()
        if ages.empty:
            age_text = "No recorded ages are available to summarize."
        else:
            age_text = (
                f"Age distribution for {len(ages):,} patients; median "
                f"{ages.median():.1f} years, ranging from {ages.min():g} to "
                f"{ages.max():g} years."
            )

        sex_counts = (
            dataframe["SEX"].map({0: "Female", 1: "Male"}).fillna("Unknown").value_counts()
        )
        sex_total = int(sex_counts.sum())
        sex_text = "Sex distribution: " + "; ".join(
            f"{label}: {count:,} ({count / sex_total:.1%})"
            for label, count in sex_counts.items()
        ) + "."

        mortality = pd.to_numeric(dataframe["LET_IS"], errors="coerce")
        deceased_count = int((mortality.notna() & mortality.ne(0)).sum())
        survived_count = int(mortality.eq(0).sum())
        unknown_count = int(mortality.isna().sum())
        known_count = deceased_count + survived_count
        mortality_text = (
            f"Recorded outcomes: {deceased_count:,} deceased and {survived_count:,} "
            f"survived among {known_count:,} known outcomes"
        )
        if known_count:
            mortality_text += f" ({deceased_count / known_count:.1%} deceased)"
        mortality_text += f"; {unknown_count:,} unknown."

        missing_percent = dataframe.isna().mean().mul(100).sort_values(ascending=False)
        missing_percent = missing_percent[missing_percent > 0]
        if missing_percent.empty:
            missing_text = "No missing values are present in the dataset."
        else:
            leading_column = str(missing_percent.index[0])
            missing_text = (
                f"Showing the 15 variables with the most missing data. "
                f"{leading_column} has the most ({missing_percent.iloc[0]:.1f}% missing)."
            )

        return {
            "age": age_text,
            "sex": sex_text,
            "mortality": mortality_text,
            "missing": missing_text,
        }


    def missingness_figure(dataframe: pd.DataFrame, columns: list[str] | None) -> go.Figure:
        selected_columns = columns or dataframe.columns.tolist()
        missing = dataframe[selected_columns].isna().T.astype(int)
        figure = go.Figure(
            data=[
                go.Heatmap(
                    z=missing.to_numpy(),
                    x=[str(index) for index in missing.columns],
                    y=missing.index.tolist(),
                    colorscale=[[0, "#ffffff"], [1, "#e74c3c"]],
                    showscale=False,
                    hovertemplate=(
                        "Column: %{y}<br>Row: %{x}<br>Missing: %{z}<extra></extra>"
                    ),
                ),
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker={
                        "symbol": "square",
                        "size": 12,
                        "color": "#ffffff",
                        "line": {"color": "#64748b", "width": 1},
                    },
                    name="Present",
                    showlegend=True,
                    hoverinfo="skip",
                ),
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker={"symbol": "square", "size": 12, "color": "#e74c3c"},
                    name="Missing",
                    showlegend=True,
                    hoverinfo="skip",
                ),
            ]
        )
        figure.update_layout(
            title="Missingness Matrix",
            xaxis_title="Row",
            yaxis_title="Column",
            height=400,
            margin={"l": 120, "r": 20, "t": 60, "b": 50},
            legend={"title": "Status"},
        )
        return figure


    def missingness_summary(dataframe: pd.DataFrame, columns: list[str] | None) -> str:
        selected_columns = columns or dataframe.columns.tolist()
        selected = dataframe[selected_columns]
        missing_counts = selected.isna().sum()
        total_missing = int(missing_counts.sum())
        if not total_missing:
            return (
                f"No missing values among {len(selected_columns):,} selected variables "
                f"and {len(dataframe):,} patients."
            )
        most_missing = missing_counts.idxmax()
        return (
            f"Missing values summary for {len(dataframe):,} patients and {len(selected_columns):,} selected variables. "
            f"Red cells mark missing values; white cells mark present values. "
            f"The selected {len(selected_columns):,} variables contain {total_missing:,} "
            f"missing cells. {most_missing} has the most "
            f"({int(missing_counts[most_missing]):,})."
        )


    def mortality_chart_summary(
        figure: go.Figure,
        sex_value: int | str | None,
        age_range: list[float] | None,
    ) -> str:
        bars = next((trace for trace in figure.data if isinstance(trace, go.Bar)), None)
        filters = []
        if sex_value in (None, "all"):
            filters.append("all sexes")
        else:
            filters.append("female patients" if int(sex_value) == 0 else "male patients")
        if age_range is not None and len(age_range) == 2:
            filters.append(f"ages {age_range[0]:g}–{age_range[1]:g}")

        if bars is None or bars.y is None or len(bars.y) == 0:
            return (
                f"No arrival-time groups are shown for the selected filters "
                f"({', '.join(filters)})."
            )

        highest_index = max(range(len(bars.y)), key=lambda index: bars.y[index])
        highest_group = bars.x[highest_index]
        highest_rate = bars.y[highest_index]
        patients = int(bars.customdata[highest_index][0])
        return (
            f"Among the plotted arrival-time groups, mortality is highest for "
            f"{highest_group} ({highest_rate:.1%}; n={patients:,}). "
            f"Error bars show 95% Wilson confidence intervals. Filters: "
            f"{', '.join(filters)}."
        )


    def hypothesis3_summary(
        dataframe: pd.DataFrame, outcome: str, views: list[str] | None
    ) -> str:
        selected_views = {"density", "points"} if views is None else set(views)
        data = dataframe.dropna(
            subset=["K_BLOOD", "NA_BLOOD", "FIBR_JELUD"]
        )
        data = data[data["FIBR_JELUD"].isin([0, 1])]
        if outcome == "vf":
            data = data[data["FIBR_JELUD"] == 1]
            outcome_text = "recorded VF cases"
        elif outcome == "no_vf":
            data = data[data["FIBR_JELUD"] == 0]
            outcome_text = "recorded no-VF cases"
        else:
            outcome_text = "both recorded outcome groups"

        outcome_details = (
            "With both outcomes selected, contours pool both groups and point color "
            "and symbol distinguish VF from no VF."
            if outcome == "both"
            else f"The outcome filter includes only {outcome_text}."
        )
        layer_text = (
            ", ".join(
                label
                for value, label in (("density", "density contours"), ("points", "patient points"))
                if value in selected_views
            )
            or "no layers"
        )
        return (
            f"The plot compares serum potassium (x) and sodium (y) for "
            f"{len(data):,} patients with non-missing measurements and VF status "
            f"({outcome_text}). Selected layers: {layer_text}. {outcome_details}"
        )



    
    def remove_outliers(self, df:pd.DataFrame, columns:list=None) -> pd.DataFrame:
        """Remove rows that contain outliers in the given columns.

        Args:
            df (pd.DataFrame): Input data.
            columns (list, optional): List of columns to remove outliers in. Defaults to None.

        Returns:
            pd.DataFrame: Cleaned data.
        """

        mask = self.detect_outlier(df=df,columns=columns)
        rows_to_drop = mask.any(axis=1)
        return df[~rows_to_drop]


class Visualizer:
    BOX_FILL_COLOR = "#974949"
    BOX_LINE_COLOR = "#7d1414"

    @staticmethod
    def is_binary(series: pd.Series) -> bool:
        return series.nunique(dropna=True) == 2

    @staticmethod
    def _binary_value_labels(column: str, series: pd.Series) -> dict:
        values = set(series.dropna().unique())
        if column == "SEX":
            if values.issubset({0, 1}):
                return {0: "Female", 1: "Male"}
            if values.issubset({"0", "1"}):
                return {"0": "Female", "1": "Male"}
        if values.issubset({0, 1}):
            return {0: "False", 1: "True"}
        if values.issubset({"0", "1"}):
            return {"0": "False", "1": "True"}
        if values.issubset({False, True}):
            return {False: "False", True: "True"}
        if values.issubset({"false", "true"}):
            return {"false": "False", "true": "True"}
        return {value: str(value) for value in sorted(values, key=str)}

    def plot_boxplot(self, df:pd.DataFrame, columns:list=None) -> list:
        """Plot a boxplot for the given DataFrame.

        Args:
            df (pd.DataFrame): Input data.
            columns (list, optional): List of columns to include. Defaults to None.
        Returns:
            list: List of Plotly graph object Figures (go.Figure).
        """
        data = df[columns] if columns else df.select_dtypes(include="number")
        data = data.select_dtypes(include="number")
        data = data.loc[
            :, [column for column in data.columns if not self.is_binary(data[column])]
        ]
        figs = []
        for col in data.columns:
            fig = px.box(data, y=col, title=f"Boxplot of {col}")
            fig.update_traces(
                fillcolor=self.BOX_FILL_COLOR,
                line_color=self.BOX_LINE_COLOR,
                marker_color=self.BOX_LINE_COLOR,
            )
            figs.append(fig)
        return figs


    def plot_distribution(
        self, df: pd.DataFrame, column: str | list[str]
    ) -> go.Figure | list[go.Figure]:
        """Plot histogram for multiple columns.

        Args:
            df (pd.DataFrame): Input data.
            column (str | list[str]): Column or columns to include.

        Returns:
            Plotly figure, or a list of figures when multiple columns are provided.
        """

        if isinstance(column, list):
            return [self.plot_distribution(df, col) for col in column]

        series = df[column]

        if self.is_binary(series):
            counts = series.value_counts(sort=False, dropna=True)
            fig = px.bar(
                x=counts.index,
                y=counts.values,
                labels={"x": column, "y": "Count"},
                title=f"Frequency of {column}",
            )
        elif not pd.api.types.is_numeric_dtype(series) or series.nunique() < 15:
            fig = px.histogram(df, x=column, title=f"Count Plot of {column}")
        else:
            fig = px.histogram(
                df,
                x=column,
                nbins=30,
                title=f"Distribution of {column}",
                marginal="box",
            )
        fig.update_traces(
            marker_color=self.BOX_FILL_COLOR,
            marker_line_color=self.BOX_LINE_COLOR,
        )
        fig.update_traces(
            fillcolor=self.BOX_FILL_COLOR,
            line_color=self.BOX_LINE_COLOR,
            selector={"type": "box"},
        )
        return fig


    def plot_correlation(self, df:pd.DataFrame, columns:str) -> go.Figure:
        """Plot correlation heatmap.

        Args:
            df (pd.DataFrame): Input data.
        Returns:
            go.Figure: Plotly figure object. 
        """
        data = df[columns] if columns else df.select_dtypes(include="number")
        numeric = data.select_dtypes(include="number")
        corr = numeric.corr()
        fig = go.Figure(
            data=go.Heatmap(
                z=corr.values,
                x=corr.columns,
                y=corr.columns,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
                colorbar=dict(title="Correlation")
            )
        )
        fig.update_layout(title="Correlation Heatmap")
        return fig


    @staticmethod
    def _empty_figure(title: str, message: str) -> go.Figure:
        figure = go.Figure()
        figure.update_layout(title=title, template="plotly_white")
        figure.add_annotation(
            text=message,
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
        return figure



    def overview(self, df: pd.DataFrame) -> dict[str, go.Figure]:
        """
        Create separate overview figures for the myocardial infarction dataset.
        """

        data = df.copy()

        # Identify mortality
        mortality = pd.to_numeric(
            data["LET_IS"], errors="coerce"
        )

        deceased = mortality.ne(0) & mortality.notna()
        survived = mortality.eq(0)

        age = pd.to_numeric(data["AGE"], errors="coerce").dropna()
        age_figure = go.Figure(
            go.Histogram(
                x=age,
                nbinsx=25,
                marker_color=self.BOX_FILL_COLOR,
                marker_line_color=self.BOX_LINE_COLOR,
                name="Age",
                showlegend=False,
            )
        )
        age_figure.update_layout(
            title="Age Distribution",
            xaxis_title="Age (years)",
            yaxis_title="Number of patients",
            height=360,
            template="plotly_white",
        )

        sex_labels = {
            0: "Female",
            1: "Male",
        }

        sex = data["SEX"].map(sex_labels).fillna("Unknown")

        sex_counts = sex.value_counts()
        sex_colors = {
            "Female": self.BOX_FILL_COLOR,
            "Male": "#2f6fb0",
            "Unknown": "#bdbdbd",
        }

        sex_figure = go.Figure(
            go.Pie(
                labels=sex_counts.index,
                values=sex_counts.values,
                hole=0.55,
                name="Sex",
                marker_colors=[sex_colors[label] for label in sex_counts.index],
                showlegend=True,
            )
        )
        sex_figure.update_layout(
            title="Sex Distribution",
            height=360,
            template="plotly_white",
            margin={"l": 20, "r": 30, "t": 55, "b": 60},
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -0.08,
                "yanchor": "top",
            },
        )

        mortality_labels = pd.Series(
            np.where(
                deceased,
                "Deceased",
                np.where(survived, "Survived", "Unknown")
            ),
            index=data.index
        )

        mortality_counts = mortality_labels.value_counts()
        mortality_colors = {
            "Deceased": self.BOX_FILL_COLOR,
            "Survived": "#2f6fb0",
            "Unknown": "#bdbdbd",
        }

        mortality_figure = go.Figure(
            go.Pie(
                labels=mortality_counts.index,
                values=mortality_counts.values,
                hole=0.55,
                name="Mortality",
                marker_colors=[
                    mortality_colors[label] for label in mortality_counts.index
                ],
                showlegend=True,
            )
        )
        mortality_figure.update_layout(
            title="Mortality Distribution",
            height=360,
            template="plotly_white",
            margin={"l": 20, "r": 30, "t": 55, "b": 60},
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -0.08,
                "yanchor": "top",
            },
        )

        missing = (
            data.isna()
            .mean()
            .mul(100)
            .sort_values(ascending=False)
        )

        missing = missing[missing > 0].head(15)

        missing_figure = go.Figure(
            go.Bar(
                x=missing.values,
                y=missing.index,
                orientation="h",
                marker_color=self.BOX_FILL_COLOR,
                showlegend=False,
                name="Missing values",
                hovertemplate=(
                    "%{y}<br>Missing: %{x:.1f}%<extra></extra>"
                ),
            )
        )
        missing_figure.update_layout(
            title="Missing Values by Feature",
            xaxis_title="Percentage missing",
            height=360,
            template="plotly_white",
        )

        return {
            "age": age_figure,
            "sex": sex_figure,
            "mortality": mortality_figure,
            "missing": missing_figure,
        }

    def hypothesis1(
        self,
        df: pd.DataFrame,
        sex: int | None = None,
        age_range: tuple[float, float] | list[float] | None = None,
    ) -> go.Figure:
        """Hypothesis 1: Patients arriving later after onset have higher mortality.

        Args:
            df (pd.DataFrame): Input data.
            sex (int, optional): Filter by sex code; None includes all sexes.
            age_range (tuple or list, optional): Inclusive minimum and maximum ages.

        Returns:
            go.Figure: Plotly figure object. 
        """
        required_columns = {"TIME_B_S", "LET_IS"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(f"Missing columns for hypothesis 1: {sorted(missing_columns)}")
        if sex is not None and "SEX" not in df.columns:
            raise ValueError("The SEX column is required to filter hypothesis 1 by sex.")
        if age_range is not None and "AGE" not in df.columns:
            raise ValueError("The AGE column is required to filter hypothesis 1 by age.")
        if age_range is not None and len(age_range) != 2:
            raise ValueError("age_range must contain a minimum and maximum age.")

        time_labels = {
            1: "<2h", 2: "2-4h", 3: "4-6h", 4: "6-8h",
            5: "8-12h", 6: "12-24h", 7: ">1d", 8: ">2d", 9: ">3d"
        }

        data = df.dropna(subset=["TIME_B_S", "LET_IS"]).copy()
        if sex is not None:
            data = data[data["SEX"] == sex]
        if age_range is not None:
            ages = pd.to_numeric(data["AGE"], errors="coerce")
            data = data[ages.between(age_range[0], age_range[1])]

        data["TIME_B_S"] = pd.to_numeric(data["TIME_B_S"], errors="coerce")
        data["mortality"] = data["LET_IS"].ne(0).astype(int)
        data = data[data["TIME_B_S"].isin(time_labels)].copy()
        if data.empty:
            return self._empty_figure(
                "Mortality Rate vs Time to Hospital",
                "No patients match the selected filters.",
            )

        data["TIME_B_S"] = data["TIME_B_S"].astype(int)
        summary = (
            data.groupby("TIME_B_S")["mortality"]
            .agg(rate="mean", patients="count")
            .reset_index()
        )
        summary["time_label"] = summary["TIME_B_S"].map(time_labels)

        z_score = 1.96
        denominator = 1 + z_score**2 / summary["patients"]
        center = (summary["rate"] + z_score**2 / (2 * summary["patients"])) / denominator
        margin = (
            z_score
            * np.sqrt(
                summary["rate"] * (1 - summary["rate"]) / summary["patients"]
                + z_score**2 / (4 * summary["patients"] ** 2)
            )
            / denominator
        )
        lower = center - margin
        upper = center + margin

        figure = go.Figure(
            go.Bar(
                x=summary["time_label"],
                y=summary["rate"],
                marker_color=self.BOX_FILL_COLOR,
                marker_line_color=self.BOX_LINE_COLOR,
                error_y={
                    "type": "data",
                    "array": (upper - summary["rate"]).tolist(),
                    "arrayminus": (summary["rate"] - lower).tolist(),
                    "visible": True,
                },
                customdata=np.column_stack((summary["patients"], lower, upper)),
                hovertemplate=(
                    "%{x}<br>Mortality: %{y:.1%}<br>Patients: %{customdata[0]}"
                    "<br>95% CI: %{customdata[1]:.1%}–%{customdata[2]:.1%}<extra></extra>"
                ),
            )
        )
        label_positions = upper + 0.04
        for time_label, label_y, rate, patients in zip(
            summary["time_label"],
            label_positions,
            summary["rate"],
            summary["patients"],
        ):
            figure.add_annotation(
                x=time_label,
                y=label_y,
                text=f"{rate:.1%}<br>n={patients}",
                showarrow=False,
                yanchor="bottom",
                font={"color": "#17243b"},
            )
        y_max = max(1.0, float(label_positions.max()) + 0.04)
        figure.update_layout(
            title="Mortality Rate vs Time to Hospital",
            xaxis_title="Time from CHD onset to hospital",
            yaxis_title="Mortality rate",
            yaxis={"range": [0, y_max], "tickformat": ".0%"},
            template="plotly_white",
        )
        return figure

    
    def hypothesis2(self, df: pd.DataFrame) -> go.Figure:
        """Compare recorded arrhythmia prevalence by sex and MI location.

        Args:
            df (pd.DataFrame): Input data.

        Returns:
            go.Figure: Plotly figure object.
        """
        mi_locations = {
            "ant_im": "Anterior",
            "inf_im": "Inferior",
            "lat_im": "Lateral",
        }
        arrhythmias = ["FIBR_PREDS", "FIBR_JELUD"]
        arrhythmia_labels = {
            "FIBR_PREDS": "Atrial fibrillation",
            "FIBR_JELUD": "Ventricular fibrillation",
        }
        required_columns = set(mi_locations) | set(arrhythmias) | {"SEX"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(
                f"Missing columns for hypothesis 2: {sorted(missing_columns)}"
            )

        records = []
        for mi, mi_label in mi_locations.items():
            for arr in arrhythmias:
                eligible = df.dropna(subset=[mi, arr, "SEX"])
                eligible = eligible[
                    eligible[mi].eq(1)
                    & eligible[arr].isin([0, 1])
                    & eligible["SEX"].isin([0, 1])
                ]
                grouped = (
                    eligible.groupby("SEX")[arr]
                    .agg(Events="sum", Patients="count", Rate="mean")
                    .reset_index()
                )
                grouped["Gender"] = grouped["SEX"].map({0: "Female", 1: "Male"})
                grouped["MI location"] = mi_label
                grouped["Arrhythmia"] = arrhythmia_labels[arr]
                records.append(grouped)

        plot_df = pd.concat(records, ignore_index=True)
        if plot_df.empty:
            return self._empty_figure(
                "Recorded Arrhythmia Prevalence by Sex and MI Location",
                "No patients have the required MI, sex, and arrhythmia values.",
            )

        fig = px.bar(
            plot_df,
            x="Gender",
            y="Rate",
            color="Arrhythmia",
            barmode="group",
            facet_col="MI location",
            custom_data=["Events", "Patients"],
            category_orders={
                "Gender": ["Female", "Male"],
                "MI location": list(mi_locations.values()),
                "Arrhythmia": list(arrhythmia_labels.values()),
            },
            labels={
                "Gender": "Sex",
                "Rate": "Patients with recorded arrhythmia",
                "Arrhythmia": "Recorded outcome",
                "MI location": "MI location",
            },
            color_discrete_map={
                "Atrial fibrillation": "#2f6fb0",
                "Ventricular fibrillation": self.BOX_FILL_COLOR,
            },
            title="Recorded Arrhythmia Prevalence by Sex and MI Location",
        )
        fig.update_traces(
            hovertemplate=(
                "%{x}<br>%{fullData.name}: %{y:.1%}"
                "<br>Recorded events: %{customdata[0]}"
                "<br>Patients with known outcome: %{customdata[1]}<extra></extra>"
            )
        )
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_layout(template="plotly_white")
        return fig

    def hypothesis3(
        self,
        df: pd.DataFrame,
        outcome: str = "both",
        views: list[str] | None = None,
    ) -> go.Figure:
        """Explore electrolyte measurements alongside recorded VF status.

        Args:
            df (pd.DataFrame): Input data.
            outcome (str): "both", "vf", or "no_vf".
            views (list[str], optional): Any combination of "density" and "points".

        Returns:
            go.Figure: Plotly figure object.
        """
        outcomes = {"both", "vf", "no_vf"}
        if outcome not in outcomes:
            raise ValueError(f"Unsupported outcome selection: {outcome}")
        selected_views = {"density", "points"} if views is None else set(views)
        invalid_views = selected_views.difference({"density", "points"})
        if invalid_views:
            raise ValueError(f"Unsupported visualization options: {sorted(invalid_views)}")

        required_columns = {"K_BLOOD", "NA_BLOOD", "FIBR_JELUD"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(f"Missing columns for hypothesis 3: {sorted(missing_columns)}")

        data = df.dropna(subset=list(required_columns)).copy()
        data = data[data["FIBR_JELUD"].isin([0, 1])]
        if outcome == "vf":
            data = data[data["FIBR_JELUD"] == 1]
        elif outcome == "no_vf":
            data = data[data["FIBR_JELUD"] == 0]
        if data.empty:
            return self._empty_figure(
                "Electrolyte Patterns vs Ventricular Fibrillation",
                "No patients match the selected outcome.",
            )
        if not selected_views:
            return self._empty_figure(
                "Electrolyte Patterns vs Ventricular Fibrillation",
                "Select density contours, patient points, or both.",
            )

        figure = go.Figure()
        if "density" in selected_views:
            figure.add_trace(
                go.Histogram2dContour(
                    x=data["K_BLOOD"],
                    y=data["NA_BLOOD"],
                    colorscale="Blues",
                    contours={"showlabels": True, "labelfont": {"size": 12}},
                    showscale=True,
                    name="Density",
                    opacity=0.6,
                )
            )

        if "points" in selected_views:
            outcomes_to_show = (
                [
                    (0, "No VF", "#2f6fb0", "circle"),
                    (1, "VF", self.BOX_FILL_COLOR, "x"),
                ]
                if outcome == "both"
                else [(1, "VF", self.BOX_FILL_COLOR, "x")]
                if outcome == "vf"
                else [(0, "No VF", "#2f6fb0", "circle")]
            )
            for code, label, color, symbol in outcomes_to_show:
                cases = data[data["FIBR_JELUD"] == code]
                if cases.empty:
                    continue
                figure.add_trace(
                    go.Scatter(
                        x=cases["K_BLOOD"],
                        y=cases["NA_BLOOD"],
                        mode="markers",
                        marker={"color": color, "size": 7, "symbol": symbol, "opacity": 0.7},
                        name=label,
                        hovertemplate=(
                            f"{label}<br>K: %{{x:.2f}}<br>Na: %{{y:.2f}}<extra></extra>"
                        ),
                    )
                )

        outcome_label = {"both": "Both outcomes", "vf": "VF", "no_vf": "No VF"}[outcome]
        figure.update_layout(
            title=f"Electrolyte Measurements by VF Status — {outcome_label} (n={len(data):,})",
            xaxis_title="Serum Potassium (K_BLOOD, mmol/L)",
            yaxis_title="Serum Sodium (NA_BLOOD, mmol/L)",
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": 1.12,
                "yanchor": "bottom",
                "title": None,
                "traceorder": "normal",
                "entrywidthmode": "fraction",
                "entrywidth": 0.25,
            },
            margin={"l": 70, "r": 110, "t": 125, "b": 70},
            template="plotly_white",
        )
        return figure

    def relationship_explorer(
        self,
        df: pd.DataFrame,
        x_column: str,
        y_column: str,
        color_column: str | None = None,
    ) -> go.Figure:
        """Explore a pair of numeric variables, optionally colored by a binary variable."""
        for column in (x_column, y_column):
            if column not in df.columns:
                raise ValueError(f"Unknown variable: {column}")
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise ValueError(f"{column} must be numeric.")
        if color_column is not None:
            if color_column not in df.columns:
                raise ValueError(f"Unknown color variable: {color_column}")
            if not self.is_binary(df[color_column]):
                raise ValueError(f"{color_column} must be binary.")

        hover_columns = [
            column
            for column in ("SEX", "FIBR_JELUD")
            if column in df.columns and column not in {x_column, y_column, color_column}
        ]
        selected_columns = list(dict.fromkeys(
            [x_column, y_column]
            + ([color_column] if color_column is not None else [])
            + hover_columns
        ))
        data = df[selected_columns].dropna(subset=[x_column, y_column]).copy()
        if data.empty:
            return self._empty_figure(
                f"{y_column} vs {x_column}",
                "No rows have values for both selected variables.",
            )

        for column in hover_columns:
            if self.is_binary(df[column]):
                data[column] = data[column].map(
                    self._binary_value_labels(column, df[column])
                )

        data.insert(0, "Row", data.index.astype(str))
        color_plot_column = None
        color_order = []
        color_discrete_map = {}
        if color_column is not None:
            color_labels = self._binary_value_labels(color_column, df[color_column])
            color_order = list(dict.fromkeys(color_labels.values()))
            data["Color"] = data[color_column].map(color_labels)
            color_plot_column = "Color"
            color_discrete_map = {
                color_order[0]: self.BOX_FILL_COLOR,
                color_order[1]: "#2f6fb0",
            }
        figure = px.scatter(
            data,
            x=x_column,
            y=y_column,
            color=color_plot_column,
            hover_data=["Row", *hover_columns],
            category_orders={"Color": color_order},
            color_discrete_map=color_discrete_map,
            labels={"Color": color_column},
            title=f"{y_column} vs {x_column}",
        )
        figure.update_traces(
            marker={
                "size": 8,
                "opacity": 0.75,
                "line": {"width": 0.5, "color": "#ffffff"},
            }
        )
        figure.update_layout(
            xaxis_title=x_column,
            yaxis_title=y_column,
            template="plotly_white",
        )
        return figure