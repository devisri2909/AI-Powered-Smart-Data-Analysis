import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


class MachineLearningModel:

    def __init__(self):
        self.model = None
        self.feature_columns = []
        self.target_column = None
        self.problem_type = None
        self.label_encoder = None
        self.results = {}

    def detect_problem_type(self, target):

        if (
            pd.api.types.is_object_dtype(target)
            or pd.api.types.is_string_dtype(target)
            or pd.api.types.is_bool_dtype(target)
            or isinstance(target.dtype, pd.CategoricalDtype)
        ):
            return "classification"

        return "regression"

    def prepare_data(self, data, target_column):

        if target_column not in data.columns:
            raise ValueError("Target column not found.")

        dataset = data.dropna(subset=[target_column]).copy()

        if len(dataset) < 5:
            raise ValueError(
                "At least 5 valid rows are required for model training."
            )

        X = dataset.drop(columns=[target_column])
        y = dataset[target_column]

        if X.empty:
            raise ValueError("No feature columns available.")

        valid_features = [
            column for column in X.columns
            if X[column].notna().any()
        ]

        X = X[valid_features]

        if X.empty:
            raise ValueError("All feature columns are empty.")

        self.feature_columns = X.columns.tolist()
        self.target_column = target_column

        return X, y

    def train_model(
        self,
        data,
        target_column,
        algorithm="Random Forest"
    ):

        X, y = self.prepare_data(data, target_column)

        numeric_columns = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = [
            column for column in X.columns
            if column not in numeric_columns
        ]

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ])

        transformers = []

        if numeric_columns:
            transformers.append(
                ("numeric", numeric_pipeline, numeric_columns)
            )

        if categorical_columns:
            transformers.append(
                ("categorical", categorical_pipeline, categorical_columns)
            )

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        self.problem_type = self.detect_problem_type(y)

        if self.problem_type == "classification":

            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y.astype(str))

            if len(np.unique(y)) < 2:
                raise ValueError(
                    "Classification requires at least two target classes."
                )

            if algorithm == "Random Forest":
                estimator = RandomForestClassifier(
                    n_estimators=150,
                    random_state=42,
                    class_weight="balanced"
                )

            elif algorithm == "Gradient Boosting":
                estimator = GradientBoostingClassifier(
                    n_estimators=100,
                    random_state=42
                )

            elif algorithm == "Logistic Regression":
                estimator = LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                )

            else:
                raise ValueError(
                    "Unsupported classification algorithm."
                )

            class_counts = pd.Series(y).value_counts()

            test_count = max(1, int(np.ceil(len(y) * 0.25)))
            train_count = len(y) - test_count

            stratify = (
                y
                if class_counts.min() >= 2
                and test_count >= len(class_counts)
                and train_count >= len(class_counts)
                else None
            )

        else:

            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError(
                    "Regression requires a numerical target column."
                )

            if algorithm == "Random Forest":
                estimator = RandomForestRegressor(
                    n_estimators=150,
                    random_state=42
                )

            elif algorithm == "Gradient Boosting":
                estimator = GradientBoostingRegressor(
                    n_estimators=100,
                    random_state=42
                )

            elif algorithm == "Linear Regression":
                estimator = LinearRegression()

            else:
                raise ValueError(
                    "Unsupported regression algorithm."
                )

            stratify = None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=stratify
        )

        self.model = Pipeline([
            ("preprocessor", preprocessor),
            ("estimator", estimator)
        ])

        self.model.fit(X_train, y_train)

        predictions = self.model.predict(X_test)

        if self.problem_type == "classification":

            results = {
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),
                "Recall": recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),
                "F1 Score": f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            }

        else:

            mse = mean_squared_error(y_test, predictions)

            results = {
                "R2 Score": r2_score(y_test, predictions),
                "Mean Absolute Error": mean_absolute_error(
                    y_test,
                    predictions
                ),
                "Root Mean Squared Error": np.sqrt(mse)
            }

        self.results = results

        return results

    def predict(self, input_data):

        if self.model is None:
            raise ValueError(
                "Please train a model before prediction."
            )

        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])

        input_data = input_data.reindex(
            columns=self.feature_columns
        )

        predictions = self.model.predict(input_data)

        if self.problem_type == "classification":
            predictions = self.label_encoder.inverse_transform(
                predictions.astype(int)
            )

        return predictions

    def save_model(self, file_path="models/trained_model.pkl"):

        if self.model is None:
            raise ValueError(
                "No trained model available to save."
            )

        directory = os.path.dirname(file_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        joblib.dump(self, file_path)

        return file_path

    @staticmethod
    def load_model(file_path="models/trained_model.pkl"):

        if not os.path.exists(file_path):
            raise FileNotFoundError(
                "Saved model file not found."
            )

        return joblib.load(file_path)