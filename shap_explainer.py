"""SHAP explainability utilities using KernelExplainer for the trained SVM pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import (
    FEATURE_NAMES,
    FRIENDLY_FEATURE_LABELS,
    LABEL_MAP,
    POSITIVE_CLASS,
    RANDOM_STATE,
    SHAP_ARTIFACTS_PATH,
    SHAP_BACKGROUND_SIZE,
    SHAP_NSAMPLES_SINGLE,
    SHAP_NSAMPLES_SUMMARY,
    SHAP_SUMMARY_SAMPLE_SIZE,
    ensure_directories,
)


def _normalize_shap_array(raw_shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across SHAP versions into a 2D array (n_samples, n_features)."""
    if isinstance(raw_shap_values, list):
        arr = np.asarray(raw_shap_values[POSITIVE_CLASS], dtype=float)
    elif hasattr(raw_shap_values, "values"):
        arr = np.asarray(raw_shap_values.values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, POSITIVE_CLASS]
    else:
        arr = np.asarray(raw_shap_values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, POSITIVE_CLASS]

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _normalize_expected_value(expected_value: Any) -> float:
    """Extract scalar expected value for the Malignant (positive) class."""
    arr = np.asarray(expected_value, dtype=float).ravel()
    if arr.size >= 2:
        return float(arr[POSITIVE_CLASS])
    return float(arr[0])


def create_predict_proba_fn(model: Pipeline):
    """Wrap the pipeline predict_proba for Malignant probability with exact feature order."""

    def _predict_malignant_prob(data: np.ndarray | pd.DataFrame) -> np.ndarray:
        if isinstance(data, pd.DataFrame):
            frame = data[FEATURE_NAMES]
        else:
            arr = np.asarray(data, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            frame = pd.DataFrame(arr, columns=FEATURE_NAMES)
        return model.predict_proba(frame)[:, POSITIVE_CLASS]

    return _predict_malignant_prob


def select_stratified_subset(
    X: pd.DataFrame,
    y: pd.Series,
    n_samples: int,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Select a stratified representative subset preserving class balance."""
    if n_samples >= len(X):
        return X[FEATURE_NAMES].copy().reset_index(drop=True), y.copy().reset_index(drop=True)

    X_sub, _, y_sub, _ = train_test_split(
        X[FEATURE_NAMES],
        y,
        train_size=n_samples,
        random_state=random_state,
        stratify=y,
    )
    return X_sub.reset_index(drop=True), y_sub.reset_index(drop=True)


def compute_and_save_shap_artifacts(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    background_size: int = SHAP_BACKGROUND_SIZE,
    sample_size: int = SHAP_SUMMARY_SAMPLE_SIZE,
    nsamples: int = SHAP_NSAMPLES_SUMMARY,
    output_path: Path = SHAP_ARTIFACTS_PATH,
) -> dict[str, Any]:
    """Compute genuine SHAP KernelExplainer values for the trained SVM and save artifacts."""
    ensure_directories()

    background_df, _ = select_stratified_subset(
        X_train, y_train, n_samples=background_size, random_state=RANDOM_STATE
    )
    sample_df, sample_y = select_stratified_subset(
        X_test, y_test, n_samples=sample_size, random_state=RANDOM_STATE
    )

    predict_fn = create_predict_proba_fn(model)
    explainer = shap.KernelExplainer(predict_fn, background_df.values)

    raw_shap = explainer.shap_values(sample_df.values, nsamples=nsamples, silent=True)
    shap_values = _normalize_shap_array(raw_shap)
    expected_value = _normalize_expected_value(explainer.expected_value)

    sample_probs = predict_fn(sample_df)
    sample_preds = model.predict(sample_df[FEATURE_NAMES]).astype(int)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "feature": FEATURE_NAMES,
                "mean_abs_shap": mean_abs_shap,
                "mean_shap": shap_values.mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance_df["rank"] = np.arange(1, len(importance_df) + 1)

    artifacts: dict[str, Any] = {
        "feature_names": list(FEATURE_NAMES),
        "background_data": background_df,
        "sample_data": sample_df,
        "sample_true_labels": sample_y.to_numpy(dtype=int),
        "sample_pred_labels": sample_preds,
        "sample_malignant_probs": sample_probs,
        "shap_values": shap_values,
        "expected_value": expected_value,
        "importance_table": importance_df,
        "background_size": int(len(background_df)),
        "sample_size": int(len(sample_df)),
        "nsamples": int(nsamples),
    }

    joblib.dump(artifacts, output_path)
    return artifacts


def load_shap_artifacts(artifacts_path: Path = SHAP_ARTIFACTS_PATH) -> dict[str, Any]:
    """Load precomputed SHAP artifacts from disk."""
    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"SHAP artifacts not found at '{artifacts_path}'. "
            "Please train the model first by running: python -m src.train_model"
        )
    return joblib.load(artifacts_path)


def explain_single_instance(
    model: Pipeline,
    instance: pd.DataFrame | dict[str, float] | np.ndarray,
    background_df: pd.DataFrame | None = None,
    nsamples: int = SHAP_NSAMPLES_SINGLE,
) -> dict[str, Any]:
    """Compute real SHAP KernelExplainer attribution for a single patient input."""
    if isinstance(instance, dict):
        instance_df = pd.DataFrame([[instance[col] for col in FEATURE_NAMES]], columns=FEATURE_NAMES)
    elif isinstance(instance, pd.DataFrame):
        instance_df = instance[FEATURE_NAMES].iloc[[0]].copy()
    else:
        arr = np.asarray(instance, dtype=float).reshape(1, -1)
        if arr.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} features, received {arr.shape[1]}.")
        instance_df = pd.DataFrame(arr, columns=FEATURE_NAMES)

    if background_df is None:
        artifacts = load_shap_artifacts()
        bg_df = artifacts["background_data"][FEATURE_NAMES]
    else:
        bg_df = background_df[FEATURE_NAMES]

    predict_fn = create_predict_proba_fn(model)
    explainer = shap.KernelExplainer(predict_fn, bg_df.values)
    raw_shap = explainer.shap_values(instance_df.values, nsamples=nsamples, silent=True)
    shap_row = _normalize_shap_array(raw_shap)[0]
    base_value = _normalize_expected_value(explainer.expected_value)
    predicted_prob = float(predict_fn(instance_df)[0])
    predicted_class = int(model.predict(instance_df)[0])

    contrib_df = (
        pd.DataFrame(
            {
                "feature": FEATURE_NAMES,
                "feature_value": instance_df.iloc[0].to_numpy(dtype=float),
                "shap_value": shap_row,
                "abs_shap": np.abs(shap_row),
                "direction": [
                    "Toward Malignant" if val > 0 else "Toward Benign" if val < 0 else "Neutral"
                    for val in shap_row
                ],
            }
        )
        .sort_values("abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    explanation_text = build_plain_english_explanation(
        predicted_class=predicted_class,
        malignant_prob=predicted_prob,
        base_value=base_value,
        contributions=contrib_df,
    )

    return {
        "feature_names": list(FEATURE_NAMES),
        "instance_df": instance_df,
        "shap_values": shap_row,
        "expected_value": base_value,
        "malignant_probability": predicted_prob,
        "predicted_class": predicted_class,
        "predicted_label": LABEL_MAP[predicted_class],
        "contributions": contrib_df,
        "explanation_text": explanation_text,
    }


def build_plain_english_explanation(
    predicted_class: int,
    malignant_prob: float,
    base_value: float,
    contributions: pd.DataFrame,
    top_k: int = 5,
) -> str:
    """Create a readable narrative describing the top SHAP drivers of a prediction."""
    label = LABEL_MAP[predicted_class]
    prob_pct = malignant_prob * 100 if predicted_class == 1 else (1.0 - malignant_prob) * 100
    base_pct = base_value * 100

    top_pos = contributions[contributions["shap_value"] > 0].head(3)
    top_neg = contributions[contributions["shap_value"] < 0].head(3)

    if predicted_class == 1:
        headline = (
            f"The tool estimated a **{malignant_prob * 100:.1f}%** chance of **Malignant (cancerous)** "
            f"and a **{(1.0 - malignant_prob) * 100:.1f}%** chance of **Benign (non-cancerous)** "
            f"compared with a starting baseline of **{base_pct:.1f}%**."
        )
    else:
        headline = (
            f"The tool estimated a **{(1.0 - malignant_prob) * 100:.1f}%** chance of **Benign (non-cancerous)** "
            f"and a **{malignant_prob * 100:.1f}%** chance of **Malignant (cancerous)** "
            f"compared with a starting baseline of **{base_pct:.1f}%**."
        )

    lines = [headline]

    if not top_pos.empty:
        pos_items = ", ".join(
            f"**{FRIENDLY_FEATURE_LABELS.get(row['feature'], row['feature'].title())}** "
            f"(value {row['feature_value']:.3g}, +{row['shap_value']*100:.1f}%)"
            for _, row in top_pos.iterrows()
        )
        lines.append(f"Measurements pushing the result **more toward Malignant**: {pos_items}.")

    if not top_neg.empty:
        neg_items = ", ".join(
            f"**{FRIENDLY_FEATURE_LABELS.get(row['feature'], row['feature'].title())}** "
            f"(value {row['feature_value']:.3g}, {row['shap_value']*100:.1f}%)"
            for _, row in top_neg.iterrows()
        )
        lines.append(f"Measurements pushing the result **more toward Benign**: {neg_items}.")

    if top_pos.empty and top_neg.empty:
        lines.append("All measurements were close to average and did not push the result strongly in either direction.")

    return " ".join(lines)
