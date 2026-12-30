"""Unit and integration tests for preprocessing, model artifacts, and inference parity."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import DataPreprocessor

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "Dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = ROOT / "models"


def _sample_customer(**overrides) -> pd.DataFrame:
    base = {
        "customerID": "TEST-001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 255.0,
    }
    base.update(overrides)
    return pd.DataFrame([base])


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="module")
def fitted_preprocessor(raw_df: pd.DataFrame) -> DataPreprocessor:
    prep = DataPreprocessor()
    prep.prepare_data(raw_df)
    return prep


def test_prepare_data_shapes_and_no_nulls(raw_df: pd.DataFrame) -> None:
    prep = DataPreprocessor()
    x_train, x_test, y_train, y_test = prep.prepare_data(raw_df)

    assert len(x_train) + len(x_test) == len(raw_df)
    assert list(x_train.columns) == list(x_test.columns)
    assert x_train.isna().sum().sum() == 0
    assert x_test.isna().sum().sum() == 0
    assert y_train.isna().sum() == 0
    assert y_test.isna().sum() == 0
    assert all(dtype != "object" for dtype in x_train.dtypes)


def test_num_services_counts_all_active_services() -> None:
    prep = DataPreprocessor()
    df_all = _sample_customer(
        PhoneService="Yes",
        MultipleLines="Yes",
        InternetService="Fiber optic",
        OnlineSecurity="Yes",
        OnlineBackup="Yes",
        DeviceProtection="Yes",
        TechSupport="Yes",
        StreamingTV="Yes",
        StreamingMovies="Yes",
    )
    df_none = _sample_customer(
        PhoneService="No",
        MultipleLines="No phone service",
        InternetService="No",
        OnlineSecurity="No internet service",
        OnlineBackup="No internet service",
        DeviceProtection="No internet service",
        TechSupport="No internet service",
        StreamingTV="No internet service",
        StreamingMovies="No internet service",
    )
    assert prep.features_engineering(df_all)["num_services"].iloc[0] == 9
    assert prep.features_engineering(df_none)["num_services"].iloc[0] == 0


def test_transform_handles_missing_total_charges_and_unseen_labels(
    fitted_preprocessor: DataPreprocessor,
) -> None:
    unseen_df = _sample_customer(
        TotalCharges=" ",
        Contract="Five year",
        PaymentMethod="Crypto",
        tenure=99,
    )
    transformed = fitted_preprocessor.transform(unseen_df)
    assert transformed.shape == (1, len(fitted_preprocessor.feature_columns_))
    assert transformed.isna().sum().sum() == 0
    assert np.isfinite(transformed.to_numpy()).all()


def test_saved_artifacts_load_and_predict() -> None:
    model_files = sorted(MODELS_DIR.glob("best_model_*.pkl"))
    assert model_files, "Expected a saved best_model_*.pkl file in models/"

    model = joblib.load(model_files[0])
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))

    high_risk = preprocessor.transform(_sample_customer())
    low_risk = preprocessor.transform(
        _sample_customer(
            gender="Male",
            Partner="Yes",
            Dependents="Yes",
            tenure=48,
            MultipleLines="Yes",
            OnlineSecurity="Yes",
            OnlineBackup="Yes",
            DeviceProtection="Yes",
            TechSupport="Yes",
            Contract="Two year",
            PaperlessBilling="No",
            PaymentMethod="Credit card (automatic)",
            MonthlyCharges=105.0,
            TotalCharges=5040.0,
        )
    )

    p_high = float(model.predict_proba(high_risk)[0, 1])
    p_low = float(model.predict_proba(low_risk)[0, 1])

    assert 0.0 <= p_high <= 1.0
    assert 0.0 <= p_low <= 1.0
    assert p_high > p_low, "High-risk profile should receive higher churn probability"
    assert metrics["metrics"]["roc_auc"] > 0.80
