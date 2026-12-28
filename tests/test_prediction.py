"""Unit tests for the reusable prediction function and live SHAP explanations."""

from __future__ import annotations

import numpy as np
import pytest

from config import FEATURE_NAMES
from src.data_loader import load_dataset
from src.prediction import predict_diagnosis
from src.preprocessing import prepare_training_data


def _get_test_samples():
    _, X, y, _ = load_dataset(save_snapshot=False)
    prepared = prepare_training_data(X, y)
    X_test, y_test = prepared["X_test"], prepared["y_test"]
    benign_idx = y_test[y_test == 0].index[0]
    malignant_idx = y_test[y_test == 1].index[0]
    return X_test.loc[benign_idx], X_test.loc[malignant_idx]


def test_prediction_benign_case_with_shap():
    benign_row, _ = _get_test_samples()
    result = predict_diagnosis(benign_row.to_dict(), include_shap=True, nsamples=80)

    assert result["predicted_class"] == 0
    assert result["predicted_label"] == "Benign"
    assert result["predicted_code"] == "B"
    assert np.isclose(
        result["benign_probability"] + result["malignant_probability"], 1.0, atol=1e-6
    )
    assert result["benign_probability"] > result["malignant_probability"]

    shap_exp = result["shap_explanation"]
    assert shap_exp is not None
    assert shap_exp["shap_values"].shape == (len(FEATURE_NAMES),)
    assert np.isfinite(shap_exp["shap_values"]).all()
    assert len(shap_exp["contributions"]) == len(FEATURE_NAMES)
    assert len(shap_exp["explanation_text"]) > 20


def test_prediction_malignant_case_with_array_input():
    _, malignant_row = _get_test_samples()
    result = predict_diagnosis(malignant_row.to_numpy(), include_shap=False)

    assert result["predicted_class"] == 1
    assert result["predicted_label"] == "Malignant"
    assert result["predicted_code"] == "M"
    assert result["malignant_probability"] > result["benign_probability"]
    assert np.isclose(
        result["benign_probability"] + result["malignant_probability"], 1.0, atol=1e-6
    )
    assert result["shap_explanation"] is None


def test_prediction_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        predict_diagnosis([1.0, 2.0, 3.0], include_shap=False)

    benign_row, _ = _get_test_samples()
    bad_dict = benign_row.to_dict()
    bad_dict["mean radius"] = -1.0
    with pytest.raises(ValueError):
        predict_diagnosis(bad_dict, include_shap=False)

    bad_dict2 = benign_row.to_dict()
    bad_dict2.pop("worst area")
    with pytest.raises(ValueError):
        predict_diagnosis(bad_dict2, include_shap=False)
