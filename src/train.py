"""Reproducible training, evaluation, and artifact export pipeline.

Usage:
    python -m src.train
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import DataPreprocessor

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def build_models(random_state: int = 42) -> dict[str, object]:
    """Instantiate candidate classification models."""
    models: dict[str, object] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, random_state=random_state
        ),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=random_state,
            eval_metric="logloss",
        )
    return models


def save_plots(
    results: dict[str, dict],
    best_name: str,
    y_test: pd.Series,
    report_dir: Path,
) -> None:
    """Generate evaluation figures with consistent, accurate labels."""
    report_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    metric_specs = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ]
    model_names = list(results.keys())

    for idx, (key, label) in enumerate(metric_specs):
        values = [results[m][key] for m in model_names]
        colors = ["#1f77b4" if m == best_name else "#702152" for m in model_names]
        axes[idx].barh(model_names, values, color=colors)
        axes[idx].set_xlabel(label, fontweight="bold")
        axes[idx].set_xlim(0, 1.05)
        axes[idx].set_title(f"{label} Comparison", fontweight="bold")
        for i, v in enumerate(values):
            axes[idx].text(v + 0.01, i, f"{v:.3f}", va="center")

    fig.delaxes(axes[5])
    plt.suptitle(
        "Customer Churn Model Comparison (Best Model Highlighted in Blue)",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(report_dir / "model_comparison_graph.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    cm = confusion_matrix(y_test, results[best_name]["y_pred"])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {best_name}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual", fontweight="bold")
    ax.set_xlabel("Predicted", fontweight="bold")
    plt.tight_layout()
    plt.savefig(report_dir / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name in model_names:
        fpr, tpr, _ = roc_curve(y_test, results[name]["y_pred_proba"])
        auc = results[name]["roc_auc"]
        lw = 2.6 if name == best_name else 1.5
        ax.plot(fpr, tpr, linewidth=lw, label=f"{name} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontweight="bold")
    ax.set_title("ROC Curves - Telco Customer Churn Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(report_dir / "roc_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(
    data_path: Path,
    models_dir: Path,
    report_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Run full preprocessing, CV + holdout evaluation, and persist artifacts."""
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data(data_path)
    x_train, x_test, y_train, y_test = preprocessor.prepare_data(
        df, test_size=test_size, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    models = build_models(random_state=random_state)
    results: dict[str, dict] = {}
    rows: list[dict] = []

    for name, model in models.items():
        cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="roc_auc")
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        y_pred_proba = model.predict_proba(x_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred)),
            "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
            "cv_roc_auc_mean": float(np.mean(cv_scores)),
            "cv_roc_auc_std": float(np.std(cv_scores)),
        }
        results[name] = {
            **metrics,
            "model": model,
            "y_pred": y_pred,
            "y_pred_proba": y_pred_proba,
        }
        rows.append(
            {
                "Model": name,
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-Score": round(metrics["f1"], 4),
                "ROC-AUC": round(metrics["roc_auc"], 4),
                "CV_ROC_AUC_Mean": round(metrics["cv_roc_auc_mean"], 4),
                "CV_ROC_AUC_Std": round(metrics["cv_roc_auc_std"], 4),
            }
        )

    comparison_df = (
        pd.DataFrame(rows)
        .sort_values("ROC-AUC", ascending=False)
        .reset_index(drop=True)
    )
    best_name = str(comparison_df.iloc[0]["Model"])
    best_model = results[best_name]["model"]

    models_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    for old_model in models_dir.glob("best_model*.pkl"):
        old_model.unlink()

    slug = best_name.lower().replace(" ", "_")
    model_path = models_dir / f"best_model_{slug}.pkl"
    preprocessor_path = models_dir / "preprocessor.pkl"
    metrics_path = models_dir / "metrics.json"
    comparison_path = report_dir / "model_comparison.csv"

    joblib.dump(best_model, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    comparison_df.to_csv(comparison_path, index=False)

    summary = {
        "best_model": best_name,
        "model_file": model_path.name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "n_features": int(len(preprocessor.feature_columns_)),
        "features": preprocessor.feature_columns_,
        "metrics": {
            "accuracy": results[best_name]["accuracy"],
            "precision": results[best_name]["precision"],
            "recall": results[best_name]["recall"],
            "f1": results[best_name]["f1"],
            "roc_auc": results[best_name]["roc_auc"],
            "cv_roc_auc_mean": results[best_name]["cv_roc_auc_mean"],
            "cv_roc_auc_std": results[best_name]["cv_roc_auc_std"],
        },
        "all_models": rows,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_plots(results, best_name, y_test, report_dir)

    print("\nModel Comparison (sorted by ROC-AUC):")
    print(comparison_df.to_string(index=False))
    print(f"\nSaved best model: {model_path}")
    print(f"Saved preprocessor: {preprocessor_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved comparison CSV: {comparison_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Telco Customer Churn models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("Dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        help="Path to the Telco Customer Churn CSV dataset.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Output directory for serialized model artifacts.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("Report"),
        help="Output directory for evaluation CSV and charts.",
    )
    args = parser.parse_args()
    train_and_evaluate(args.data, args.models_dir, args.report_dir)


if __name__ == "__main__":
    main()
