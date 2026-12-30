# Customer Churn Prediction System

[![CI](https://github.com/MeetMevada07/Customer-Churn-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/MeetMevada07/Customer-Churn-Prediction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end machine learning project that predicts telecom customer churn using a **leak-free preprocessing pipeline**, **5-fold stratified cross-validation**, automated **GitHub Actions CI**, and an interactive **Streamlit** web application with strict **train–serve parity**.

---

## Architecture

```mermaid
flowchart LR
    A["Raw CSV Dataset<br/>(7,043 rows × 21 cols)"] --> B["Stratified Train/Test Split<br/>(80% / 20%)"]
    B --> C["DataPreprocessor (Fit on Train)<br/>Median Impute · Feature Engineering<br/>Label Encoding · StandardScaler"]
    C --> D["Model Training & 5-Fold CV<br/>LogReg · Decision Tree<br/>Random Forest · Gradient Boosting"]
    D --> E["Best Model Artifacts<br/>best_model_*.pkl · preprocessor.pkl<br/>metrics.json"]
    E --> F["Streamlit App (app.py)<br/>Live Prediction · Risk Factors<br/>Probability Breakdown"]
```

---

## Key Features

- **Leak-free preprocessing (`src/data_preprocessing.py`)**: Splits data before fitting median imputation (`TotalCharges`), categorical encoders, and `StandardScaler` so no test-set statistics leak into training.
- **Strict train–serve parity**: Both `src/train.py` and `app.py` call the exact same fitted `DataPreprocessor.transform()` pipeline, including safe handling of missing values, out-of-range tenure, and unseen categorical labels.
- **Reproducible CLI training (`src/train.py`)**: Evaluates candidate classifiers with both 5-fold stratified cross-validation and a held-out 20% test set, exports serialized artifacts (`models/`), metrics (`models/metrics.json`), and evaluation charts (`Report/`).
- **Interactive web app (`app.py`)**: Side-by-side customer form and prediction panel with quick high-risk / low-risk preset profiles, dynamic sidebar metrics loaded from `models/metrics.json`, Plotly confidence breakdown, and interpretable churn risk factors.
- **Automated testing & CI**: `pytest` suite (`tests/test_pipeline.py`) executed automatically on every push and pull request via [GitHub Actions](.github/workflows/ci.yml).

---

## Model Performance

Trained on the IBM Telco Customer Churn dataset (`Dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv`: **7,043 rows**, **5,634 train / 1,409 test**, **26.5% churn rate**, **22 engineered features**).

Results from [`Report/model_comparison.csv`](Report/model_comparison.csv) (sorted by held-out ROC-AUC):

| Model | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** *(active)* | **0.8041** | 0.6623 | **0.5348** | **0.5917** | **0.8453** | 0.8472 ± 0.0111 |
| Gradient Boosting | 0.8041 | **0.6667** | 0.5241 | 0.5868 | 0.8435 | **0.8476 ± 0.0123** |
| Random Forest | 0.7942 | 0.6458 | 0.4973 | 0.5619 | 0.8357 | 0.8417 ± 0.0098 |
| Decision Tree | 0.7630 | 0.5565 | 0.5267 | 0.5412 | 0.7523 | 0.7415 ± 0.0109 |

> **Why Logistic Regression?** It achieves the highest held-out ROC-AUC (`0.8453`), F1-score (`0.5917`), and recall (`0.5348`) while staying fast, well-calibrated, and easy to interpret.

---

## Feature Engineering

Three domain-specific features are engineered inside `DataPreprocessor.features_engineering()`:

| Feature | Definition | Purpose |
|---|---|---|
| `tenure_group` | Binned tenure (`0–12`, `13–24`, `25–48`, `49–72` months) | Captures non-linear early-lifecycle churn risk |
| `avg_monthly_per_tenure` | `TotalCharges / (tenure + 1)` | Smooths average historical monthly spend |
| `num_services` | Count of active services across all 9 phone, internet, and add-on columns (`0–9`) | Measures product stickiness / ecosystem lock-in |

---

## Project Structure

```text
Customer-Churn-Prediction/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI (compile check + pytest)
├── Dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── Notebook/
│   ├── 01_eda.ipynb                     # Exploratory data analysis
│   ├── 02_data_preprocessing.ipynb      # Preprocessing exploration
│   └── 03_model_training.ipynb          # Model training experiments
├── Report/
│   ├── Categorical_analysis.png
│   ├── churn_distribution.png
│   ├── confusion_matrix.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.csv
│   ├── model_comparison_graph.png
│   ├── numerical_analysis.jpg
│   ├── roc_curve.png
│   ├── Screenshot_1.png
│   ├── Screenshot_2.png
│   └── Screenshot_3.png
├── models/
│   ├── best_model_logistic_regression.pkl
│   ├── preprocessor.pkl
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py            # Leak-free DataPreprocessor class
│   └── train.py                         # Reproducible training & evaluation CLI
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py                 # Unit & integration tests
├── .gitignore
├── app.py                               # Streamlit web application
├── LICENSE                              # MIT License
├── README.md
└── requirements.txt
```

---

## Quickstart

### 1. Clone and set up environment

```bash
git clone https://github.com/MeetMevada07/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser. Use the sidebar buttons (**Load High-Risk Profile** / **Load Low-Risk Profile**) to explore predictions immediately.

### 3. Retrain models & regenerate reports

```bash
python -m src.train
```

### 4. Run the test suite

```bash
pip install pytest
pytest -v
```

---

## Evaluation Visuals

### Model Comparison
![Model Comparison](Report/model_comparison_graph.png)

### ROC Curves
![ROC Curves](Report/roc_curve.png)

### Confusion Matrix (Best Model)
![Confusion Matrix](Report/confusion_matrix.png)

### Exploratory Data Analysis
| Churn Distribution | Correlation Heatmap |
|---|---|
| ![Churn Distribution](Report/churn_distribution.png) | ![Correlation Heatmap](Report/correlation_heatmap.png) |

---

## Application Preview

| Input Form | Prediction Output | Risk Breakdown |
|---|---|---|
| ![App Screenshot 1](Report/Screenshot_1.png) | ![App Screenshot 2](Report/Screenshot_2.png) | ![App Screenshot 3](Report/Screenshot_3.png) |

---

## Roadmap

- Add SHAP-based local explanations per customer prediction
- Support batch CSV upload & downloadable risk-scored exports
- Tune decision thresholds using business cost of false positives vs. false negatives
- Add optional XGBoost / LightGBM benchmarking with Optuna hyperparameter tuning

---

## Credits & License

Based on the IBM Telco Customer Churn dataset. Licensed under the [MIT License](LICENSE).
