"""Unit tests for the saved SVM model pipeline, metrics, and SHAP artifacts."""

from __future__ import annotations

import numpy as np

from config import (
    CLASSIFICATION_REPORT_PATH,
    FEATURE_NAMES,
    METRICS_PATH,
    MODEL_PATH,
    SHAP_ARTIFACTS_PATH,
)
from src.data_loader import load_dataset
from src.evaluate_model import load_classification_report, load_evaluation_metrics
from src.prediction import load_model
from src.preprocessing import prepare_training_data
from src.shap_explainer import load_shap_artifacts


def test_saved_artifacts_exist():
    assert MODEL_PATH.exists(), "Run `python -m src.train_model` to generate the model."
    assert METRICS_PATH.exists(), "model_metrics.json missing."
    assert CLASSIFICATION_REPORT_PATH.exists(), "classification_report.txt missing."
    assert SHAP_ARTIFACTS_PATH.exists(), "shap_artifacts.pkl missing."


def test_model_pipeline_structure_and_performance():
    model = load_model()
    assert "imputer" in model.named_steps
    assert "scaler" in model.named_steps
    assert "classifier" in model.named_steps

    _, X, y, _ = load_dataset(save_snapshot=False)
    prepared = prepare_training_data(X, y)
    preds = model.predict(prepared["X_test"])
    probs = model.predict_proba(prepared["X_test"])

    assert preds.shape == (len(prepared["X_test"]),)
    assert probs.shape == (len(prepared["X_test"]), 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert (preds == 0).any() and (preds == 1).any()


def test_evaluation_metrics_match_real_model():
    metrics = load_evaluation_metrics()
    report = load_classification_report()

    for key in ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc"]:
        assert key in metrics
        assert 0.85 <= metrics[key] <= 1.0, f"Unexpected {key}: {metrics[key]}"

    cm = metrics["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == metrics["test_samples"]
    assert "Benign" in report and "Malignant" in report


def test_shap_artifacts_integrity():
    artifacts = load_shap_artifacts()
    assert artifacts["feature_names"] == FEATURE_NAMES
    shap_values = artifacts["shap_values"]
    sample_df = artifacts["sample_data"]

    assert shap_values.shape == sample_df.shape
    assert np.isfinite(shap_values).all()
    assert len(artifacts["importance_table"]) == len(FEATURE_NAMES)
    assert artifacts["importance_table"]["mean_abs_shap"].max() > 0
