"""Data preprocessing and feature engineering pipeline for Telco Customer Churn.

Designed for strict train-serve parity: the exact same fitted ``DataPreprocessor``
instance is used during model training (``src/train.py``) and live inference
(``app.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BINARY_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERICAL_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_per_tenure",
]

TARGET_COL = "Churn"


class DataPreprocessor:
    """End-to-end preprocessor for Telco Customer Churn data.

    Fits median imputation (for ``TotalCharges``), categorical ``LabelEncoder``
    mappings, and numerical ``StandardScaler`` strictly on the training split to
    prevent data leakage, and safely transforms unseen inference records.
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.total_charges_median_: float = 0.0
        self.feature_columns_: list[str] = []
        self.is_fitted_: bool = False

    def load_data(self, filepath: str | Path) -> pd.DataFrame:
        """Load raw CSV data from ``filepath``."""
        return pd.read_csv(filepath)

    def handling_missing_values(
        self, df: pd.DataFrame, fit: bool = False
    ) -> pd.DataFrame:
        """Coerce ``TotalCharges`` to numeric and impute missing values with the train median."""
        df = df.copy()
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        if fit:
            median = float(df["TotalCharges"].median())
            self.total_charges_median_ = 0.0 if np.isnan(median) else median

        if df["TotalCharges"].isna().any():
            df["TotalCharges"] = df["TotalCharges"].fillna(self.total_charges_median_)

        return df

    def features_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific engineered features for churn prediction.

        Added features:
        - ``tenure_group``: ordinal bucket (0: 0-12m, 1: 13-24m, 2: 25-48m, 3: 49+m)
        - ``avg_monthly_per_tenure``: ``TotalCharges / (tenure + 1)``
        - ``num_services``: count of subscribed services across ``SERVICE_COLS``
        """
        df = df.copy()

        tenure_clipped = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).clip(0, 72)
        df["tenure_group"] = (
            pd.cut(
                tenure_clipped,
                bins=[-1, 12, 24, 48, 73],
                labels=[0, 1, 2, 3],
                include_lowest=True,
            )
            .astype(int)
        )

        df["avg_monthly_per_tenure"] = df["TotalCharges"] / (df["tenure"] + 1)
        df["avg_monthly_per_tenure"] = (
            df["avg_monthly_per_tenure"].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        )

        num_services = pd.Series(0, index=df.index, dtype=int)
        for col in SERVICE_COLS:
            if col in df.columns:
                if col == "InternetService":
                    num_services += df[col].isin(["DSL", "Fiber optic"]).astype(int)
                else:
                    num_services += (df[col] == "Yes").astype(int)
        df["num_services"] = num_services

        return df

    def encode_features(
        self, df: pd.DataFrame, is_training: bool = False
    ) -> pd.DataFrame:
        """Encode binary, gender, target (when present), and categorical features."""
        df = df.copy()

        if "customerID" in df.columns:
            df = df.drop("customerID", axis=1)

        for col in BINARY_COLS:
            if col in df.columns:
                df[col] = df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

        if "gender" in df.columns:
            df["gender"] = df["gender"].map({"Male": 1, "Female": 0}).fillna(0).astype(int)

        if TARGET_COL in df.columns:
            df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})

        if is_training:
            categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
            self.label_encoders = {}
            for col in categorical_cols:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        else:
            for col, le in self.label_encoders.items():
                if col in df.columns:
                    known = set(le.classes_)
                    fallback = le.classes_[0]
                    safe_values = df[col].astype(str).apply(
                        lambda x: x if x in known else fallback
                    )
                    df[col] = le.transform(safe_values)

        return df

    def scale_features(
        self,
        x_train: pd.DataFrame,
        x_test: pd.DataFrame | None = None,
        is_training: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame | None]:
        """Standardize numerical features using a scaler fitted on ``x_train``."""
        x_train = x_train.copy()
        num_cols = [c for c in NUMERICAL_COLS if c in x_train.columns]

        if is_training:
            x_train[num_cols] = self.scaler.fit_transform(x_train[num_cols])
            if x_test is not None:
                x_test = x_test.copy()
                x_test[num_cols] = self.scaler.transform(x_test[num_cols])
        else:
            x_train[num_cols] = self.scaler.transform(x_train[num_cols])

        return x_train, x_test

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform raw inference records using the fitted preprocessing pipeline."""
        if not self.is_fitted_:
            raise RuntimeError("DataPreprocessor must be fitted before calling transform().")

        df = self.handling_missing_values(df, fit=False)
        df = self.features_engineering(df)
        df = self.encode_features(df, is_training=False)

        if TARGET_COL in df.columns:
            df = df.drop(TARGET_COL, axis=1)

        df, _ = self.scale_features(df, is_training=False)
        return df[self.feature_columns_]

    def prepare_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Run the full leak-free training/test preprocessing pipeline.

        Splits before fitting the median imputer, label encoders, and scaler so
        no test-set statistics leak into training.
        """
        df = df.copy()
        if TARGET_COL not in df.columns:
            raise ValueError(f"Expected target column '{TARGET_COL}' in dataframe.")

        y = df[TARGET_COL].map({"Yes": 1, "No": 0})
        if y.isna().any():
            raise ValueError("Target column 'Churn' contains unexpected values.")
        x = df.drop(TARGET_COL, axis=1)

        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_size, random_state=random_state, stratify=y
        )

        x_train = self.handling_missing_values(x_train, fit=True)
        x_train = self.features_engineering(x_train)
        x_train = self.encode_features(x_train, is_training=True)
        x_train, _ = self.scale_features(x_train, is_training=True)
        self.feature_columns_ = x_train.columns.tolist()
        self.is_fitted_ = True

        x_test = self.transform(x_test)
        return x_train, x_test, y_train, y_test


if __name__ == "__main__":
    default_path = Path("Dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    preprocessor = DataPreprocessor()
    raw_df = preprocessor.load_data(default_path)
    X_tr, X_te, y_tr, y_te = preprocessor.prepare_data(raw_df)

    print("Preprocessing completed successfully.")
    print(f"Train shape: {X_tr.shape}, Test shape: {X_te.shape}")
    print(f"Features ({len(preprocessor.feature_columns_)}): {preprocessor.feature_columns_}")
    print(f"Train churn rate: {y_tr.mean() * 100:.2f}%, Test churn rate: {y_te.mean() * 100:.2f}%")
