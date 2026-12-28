"""Unit tests for data loading, cleaning, preprocessing, and validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import FEATURE_NAMES, RANDOM_STATE, TEST_SIZE
from src.data_loader import inspect_dataset, load_dataset
from src.preprocessing import build_svm_pipeline, clean_features, prepare_training_data, split_data
from utils.validation import validate_features


def test_load_dataset_structure_and_labels():
    df, X, y, source = load_dataset(save_snapshot=False)
    assert len(df) == 569
    assert X.shape == (569, 30)
    assert list(X.columns) == FEATURE_NAMES
    assert set(y.unique()) == {0, 1}
    # Benign (0) = 357, Malignant (1) = 212
    assert int((y == 0).sum()) == 357
    assert int((y == 1).sum()) == 212
    assert isinstance(source, str) and len(source) > 0


def test_inspect_dataset_counts():
    df, X, y, _ = load_dataset(save_snapshot=False)
    info = inspect_dataset(df, X, y)
    assert info["n_rows"] == 569
    assert info["n_features"] == 30
    assert info["total_missing_values"] == 0
    assert info["duplicate_rows"] == 0
    assert info["class_counts"] == {"Benign": 357, "Malignant": 212}


def test_clean_features_drops_id_and_duplicates():
    _, X, y, _ = load_dataset(save_snapshot=False)
    X_dirty = X.iloc[:10].copy()
    y_dirty = y.iloc[:10].copy()
    X_dirty["id"] = range(10)
    # Add one duplicate row
    X_dirty = pd.concat([X_dirty, X_dirty.iloc[[0]]], ignore_index=True)
    y_dirty = pd.concat([y_dirty, y_dirty.iloc[[0]]], ignore_index=True)

    X_clean, y_clean, summary = clean_features(X_dirty, y_dirty, drop_duplicates=True)
    assert "id" not in X_clean.columns
    assert list(X_clean.columns) == FEATURE_NAMES
    assert len(X_clean) == 10
    assert len(y_clean) == 10
    assert summary["dropped_id_columns"] == 1
    assert summary["duplicates_removed"] == 1


def test_stratified_split_preserves_ratio():
    _, X, y, _ = load_dataset(save_snapshot=False)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    assert len(X_train) + len(X_test) == len(X)
    assert abs(y_train.mean() - y_test.mean()) < 0.02
    assert list(X_train.columns) == FEATURE_NAMES
    assert list(X_test.columns) == FEATURE_NAMES


def test_pipeline_prevents_leakage_and_fits():
    _, X, y, _ = load_dataset(save_snapshot=False)
    prepared = prepare_training_data(X, y)
    pipe = build_svm_pipeline(kernel="rbf", C=1.0, gamma="scale", probability=True)
    pipe.fit(prepared["X_train"], prepared["y_train"])

    scaler = pipe.named_steps["scaler"]
    # Scaler mean must match training set mean, NOT full dataset mean
    train_mean_0 = prepared["X_train"].iloc[:, 0].mean()
    assert np.isclose(scaler.mean_[0], train_mean_0, rtol=1e-6)


def test_validate_features_accepts_valid_and_rejects_invalid():
    _, X, _, _ = load_dataset(save_snapshot=False)
    valid_dict = {col: float(X[col].iloc[0]) for col in FEATURE_NAMES}
    is_valid, errors, _, cleaned = validate_features(valid_dict)
    assert is_valid is True
    assert errors == []
    assert len(cleaned) == 30

    # Missing feature
    incomplete = dict(valid_dict)
    incomplete.pop("mean radius")
    ok, errs, _, _ = validate_features(incomplete)
    assert ok is False
    assert any("Missing" in e for e in errs)

    # Negative value
    negative = dict(valid_dict)
    negative["mean radius"] = -5.0
    ok, errs, _, _ = validate_features(negative)
    assert ok is False
    assert any("negative" in e.lower() for e in errs)

    # NaN value
    nan_dict = dict(valid_dict)
    nan_dict["mean texture"] = float("nan")
    ok, errs, _, _ = validate_features(nan_dict)
    assert ok is False
    assert any("finite" in e.lower() for e in errs)

    # Non-numeric string
    str_dict = dict(valid_dict)
    str_dict["mean area"] = "invalid"
    ok, errs, _, _ = validate_features(str_dict)
    assert ok is False
    assert any("valid number" in e.lower() for e in errs)
