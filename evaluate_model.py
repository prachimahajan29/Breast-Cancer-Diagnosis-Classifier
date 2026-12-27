"""Model evaluation metrics, curves, and report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from config import (
    CLASSIFICATION_REPORT_PATH,
    FEATURE_NAMES,
    LABEL_MAP,
    METRICS_PATH,
    POSITIVE_CLASS,
    ensure_directories,
)


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Evaluate a fitted classification pipeline on unseen test data."""
    X_ordered = X_test[FEATURE_NAMES]
    y_true = np.asarray(y_test, dtype=int)
    y_pred = model.predict(X_ordered)
    y_prob = model.predict_proba(X_ordered)[:, POSITIVE_CLASS]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob, pos_label=POSITIVE_CLASS)
    precision_vals, recall_vals, pr_thresholds = precision_recall_curve(
        y_true, y_prob, pos_label=POSITIVE_CLASS
    )

    target_names = [LABEL_MAP[0], LABEL_MAP[1]]
    report_str = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    report_dict = classification_report(
        y_true, y_pred, target_names=target_names, digits=4, output_dict=True
    )

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "specificity": float(specificity),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "test_samples": int(len(y_true)),
        "positive_class": LABEL_MAP[POSITIVE_CLASS],
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "labels": target_names,
        },
        "roc_curve": {
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
            "thresholds": [float(v) if np.isfinite(v) else 1.0 for v in roc_thresholds],
        },
        "pr_curve": {
            "precision": [float(v) for v in precision_vals],
            "recall": [float(v) for v in recall_vals],
            "thresholds": [float(v) for v in pr_thresholds],
        },
        "classification_report": report_dict,
    }

    if extra_metadata:
        metrics.update(extra_metadata)

    return metrics, report_str


def save_evaluation_reports(
    metrics: dict[str, Any],
    report_str: str,
    metrics_path: Path = METRICS_PATH,
    report_path: Path = CLASSIFICATION_REPORT_PATH,
) -> None:
    """Persist evaluation metrics JSON and text classification report."""
    ensure_directories()
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write("Breast Cancer Diagnosis Classifier — SVM Classification Report\n")
        fh.write("=" * 64 + "\n")
        fh.write(f"Positive Class: {metrics.get('positive_class', 'Malignant')} (1)\n")
        fh.write(f"Test Samples: {metrics.get('test_samples', 'N/A')}\n")
        if "best_params" in metrics:
            fh.write(f"Best Parameters: {metrics['best_params']}\n")
        fh.write("=" * 64 + "\n\n")
        fh.write(report_str)
        fh.write("\nSummary Metrics (Positive Class = Malignant)\n")
        fh.write("-" * 44 + "\n")
        fh.write(f"Accuracy          : {metrics['accuracy']:.4f}\n")
        fh.write(f"Precision         : {metrics['precision']:.4f}\n")
        fh.write(f"Recall (Sens.)    : {metrics['recall']:.4f}\n")
        fh.write(f"Specificity       : {metrics['specificity']:.4f}\n")
        fh.write(f"F1-Score          : {metrics['f1_score']:.4f}\n")
        fh.write(f"ROC-AUC           : {metrics['roc_auc']:.4f}\n")
        fh.write(f"Avg. Precision    : {metrics['average_precision']:.4f}\n")


def load_evaluation_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load saved evaluation metrics from disk."""
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Evaluation metrics not found at '{metrics_path}'. "
            "Please train the model first by running: python -m src.train_model"
        )
    with metrics_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_classification_report(report_path: Path = CLASSIFICATION_REPORT_PATH) -> str:
    """Load saved text classification report from disk."""
    if not report_path.exists():
        raise FileNotFoundError(
            f"Classification report not found at '{report_path}'. "
            "Please train the model first by running: python -m src.train_model"
        )
    return report_path.read_text(encoding="utf-8")
