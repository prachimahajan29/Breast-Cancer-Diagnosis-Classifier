"""Reusable model loading and prediction pipeline with SHAP explainability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config import (
    FEATURE_NAMES,
    LABEL_MAP,
    LABEL_SHORT_MAP,
    MODEL_PATH,
    POSITIVE_CLASS,
    SHAP_NSAMPLES_SINGLE,
)
from src.shap_explainer import explain_single_instance, load_shap_artifacts
from utils.validation import load_feature_stats, validate_features


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    """Load the saved preprocessing + SVM classification pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{model_path}'.\n"
            "Please train the model first by running:\n"
            "    python -m src.train_model"
        )
    model = joblib.load(model_path)
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise ValueError(
            f"Loaded object at '{model_path}' is not a valid probabilistic classifier pipeline."
        )
    return model


def _coerce_to_dict(features: dict[str, Any] | list[float] | np.ndarray | pd.Series) -> dict[str, Any]:
    """Convert supported feature input formats into a canonical feature dictionary."""
    if isinstance(features, dict):
        return features
    if isinstance(features, pd.Series):
        return {name: features[name] for name in FEATURE_NAMES if name in features.index}
    arr = np.asarray(features).ravel()
    if arr.size != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} feature values in canonical order, got {arr.size}."
        )
    return {name: arr[idx] for idx, name in enumerate(FEATURE_NAMES)}


def predict_diagnosis(
    features: dict[str, Any] | list[float] | np.ndarray | pd.Series,
    model: Pipeline | None = None,
    include_shap: bool = True,
    nsamples: int = SHAP_NSAMPLES_SINGLE,
) -> dict[str, Any]:
    """Predict breast tumor diagnosis (Benign vs Malignant) with optional SHAP explanation.

    Steps:
    1. Accepts all 30 feature values in canonical order or dictionary form.
    2. Validates completeness, numeric types, finiteness, and physical bounds.
    3. Loads the persisted preprocessing + SVM pipeline (does not retrain).
    4. Applies identical preprocessing (imputer + StandardScaler) inside the pipeline.
    5. Predicts class label and class probabilities.
    6. Computes genuine SHAP KernelExplainer attributions for this exact input.
    """
    feature_dict = _coerce_to_dict(features)
    feature_stats = load_feature_stats()
    is_valid, errors, warnings, cleaned = validate_features(feature_dict, feature_stats)
    if not is_valid:
        raise ValueError("Invalid feature input: " + "; ".join(errors))

    pipeline = model if model is not None else load_model()

    # Maintain exact training feature order
    input_df = pd.DataFrame([[cleaned[col] for col in FEATURE_NAMES]], columns=FEATURE_NAMES)

    pred_class = int(pipeline.predict(input_df)[0])
    probs = pipeline.predict_proba(input_df)[0]
    benign_prob = float(probs[0])
    malignant_prob = float(probs[POSITIVE_CLASS])

    result: dict[str, Any] = {
        "predicted_class": pred_class,
        "predicted_label": LABEL_MAP[pred_class],
        "predicted_code": LABEL_SHORT_MAP[pred_class],
        "benign_probability": benign_prob,
        "malignant_probability": malignant_prob,
        "predicted_probability": malignant_prob if pred_class == POSITIVE_CLASS else benign_prob,
        "input_features": cleaned,
        "input_df": input_df,
        "warnings": warnings,
        "shap_explanation": None,
    }

    if include_shap:
        artifacts = load_shap_artifacts()
        shap_exp = explain_single_instance(
            model=pipeline,
            instance=input_df,
            background_df=artifacts["background_data"],
            nsamples=nsamples,
        )
        result["shap_explanation"] = shap_exp

    return result
