import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


class DataVisualizer:

    def __init__(self, data):
        self.data = data.copy()

    def get_numeric_columns(self):
        return self.data.select_dtypes(
            include=np.number
        ).columns.tolist()

    def get_categorical_columns(self):
        return self.data.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

    def create_histogram(self, column):

        if column not in self.data.columns:
            raise ValueError("Column not found in dataset.")

        if not pd.api.types.is_numeric_dtype(self.data[column]):
            raise ValueError("Histogram requires a numerical column.")

        figure = px.histogram(
            self.data,
            x=column,
            title=f"Distribution of {column}",
            color_discrete_sequence=["#818cf8"],
            template="plotly_dark"
        )

        return figure

    def create_boxplot(self, column):

        if column not in self.data.columns:
            raise ValueError("Column not found in dataset.")

        figure = px.box(
            self.data,
            y=column,
            title=f"Box Plot of {column}",
            color_discrete_sequence=["#a78bfa"],
            template="plotly_dark"
        )

        return figure

    def create_scatter_plot(self, x_column, y_column):

        if x_column not in self.data.columns:
            raise ValueError("X-axis column not found.")

        if y_column not in self.data.columns:
            raise ValueError("Y-axis column not found.")

        figure = px.scatter(
            self.data,
            x=x_column,
            y=y_column,
            title=f"{x_column} vs {y_column}",
            color_discrete_sequence=["#60a5fa"],
            template="plotly_dark"
        )

        return figure

    def create_bar_chart(self, column):

        if column not in self.data.columns:
            raise ValueError("Column not found in dataset.")

        counts = (
            self.data[column]
            .astype(str)
            .value_counts()
            .head(20)
            .reset_index()
        )

        counts.columns = [column, "Count"]

        figure = px.bar(
            counts,
            x=column,
            y="Count",
            title=f"Category Distribution of {column}",
            color="Count",
            color_continuous_scale="Purples",
            template="plotly_dark"
        )

        return figure

    def create_correlation_heatmap(self):

        numeric_data = self.data.select_dtypes(
            include=np.number
        )

        if len(numeric_data.columns) < 2:
            raise ValueError(
                "At least two numerical columns are required."
            )

        correlation = numeric_data.corr()

        figure = px.imshow(
            correlation,
            text_auto=True,
            color_continuous_scale="Purples",
            title="Correlation Heatmap",
            template="plotly_dark"
        )

        return figure

    def create_pie_chart(self, column):

        if column not in self.data.columns:
            raise ValueError("Column not found in dataset.")

        counts = (
            self.data[column]
            .astype(str)
            .value_counts()
            .head(10)
            .reset_index()
        )

        counts.columns = [column, "Count"]

        figure = px.pie(
            counts,
            names=column,
            values="Count",
            title=f"Distribution of {column}",
            template="plotly_dark"
        )

        return figure

    def get_chart_summary(self):

        return {
            "numeric_columns": self.get_numeric_columns(),
            "categorical_columns": self.get_categorical_columns(),
            "total_columns": len(self.data.columns),
            "total_rows": len(self.data)
        }