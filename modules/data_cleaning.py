import pandas as pd
import numpy as np


class DataCleaner:

    def __init__(self, data):
        self.data = data.copy()

    def get_missing_values(self):
        return self.data.isnull().sum()

    def remove_duplicates(self):
        self.data = self.data.drop_duplicates().reset_index(drop=True)
        return self.data

    def handle_missing_values(self, strategy="mean"):

        if strategy == "drop":
            self.data = self.data.dropna()

        elif strategy == "mean":
            numeric_columns = self.data.select_dtypes(
                include=np.number
            ).columns

            for column in numeric_columns:
                if self.data[column].isnull().any():
                    self.data[column] = self.data[column].fillna(
                        self.data[column].mean()
                    )

            categorical_columns = self.data.select_dtypes(
                exclude=np.number
            ).columns

            for column in categorical_columns:
                if self.data[column].isnull().any():
                    mode_values = self.data[column].mode()

                    if not mode_values.empty:
                        self.data[column] = self.data[column].fillna(
                            mode_values[0]
                        )

        elif strategy == "median":
            numeric_columns = self.data.select_dtypes(
                include=np.number
            ).columns

            for column in numeric_columns:
                if self.data[column].isnull().any():
                    self.data[column] = self.data[column].fillna(
                        self.data[column].median()
                    )

            categorical_columns = self.data.select_dtypes(
                exclude=np.number
            ).columns

            for column in categorical_columns:
                if self.data[column].isnull().any():
                    mode_values = self.data[column].mode()

                    if not mode_values.empty:
                        self.data[column] = self.data[column].fillna(
                            mode_values[0]
                        )

        elif strategy == "mode":
            for column in self.data.columns:
                if self.data[column].isnull().any():
                    mode_values = self.data[column].mode()

                    if not mode_values.empty:
                        self.data[column] = self.data[column].fillna(
                            mode_values[0]
                        )

        elif strategy == "zero":
            self.data = self.data.fillna(0)

        return self.data

    def remove_empty_columns(self):
        self.data = self.data.dropna(axis=1, how="all")
        return self.data

    def clean_column_names(self):
        self.data.columns = [
            str(column).strip().lower().replace(" ", "_")
            for column in self.data.columns
        ]

        return self.data

    def get_cleaned_data(self):
        return self.data

    def get_data_quality_report(self):

        report = pd.DataFrame({
            "Column": self.data.columns,
            "Data Type": self.data.dtypes.astype(str).values,
            "Missing Values": self.data.isnull().sum().values,
            "Missing Percentage": (
                self.data.isnull().mean().values * 100
            ).round(2),
            "Unique Values": self.data.nunique().values
        })

        return report