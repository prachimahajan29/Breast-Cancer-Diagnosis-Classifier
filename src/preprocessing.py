"""Preprocessing pipeline, data cleaning, and stratified splitting."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import FEATURE_NAMES, RANDOM_STATE, TEST_SIZE

ID_CANDIDATE_COLUMNS = {"id", "patient_id", "sample_id", "unnamed: 0", "unnamed: 32"}


def clean_features(
    X: pd.DataFrame,
    y: pd.Series | None = None,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None, dict[str, int]]:
    """Clean raw feature DataFrame by dropping ID columns and duplicate rows.

    Missing values are NOT imputed globally here to avoid data leakage; median
    imputation is performed inside the Scikit-learn ``Pipeline`` fitted only on
    training folds.
    """
    cleaned_X = X.copy()
    dropped_id_cols = [
        col for col in cleaned_X.columns if col.strip().lower() in ID_CANDIDATE_COLUMNS
    ]
    if dropped_id_cols:
        cleaned_X = cleaned_X.drop(columns=dropped_id_cols)

    # Ensure exact canonical column order
    missing_features = [col for col in FEATURE_NAMES if col not in cleaned_X.columns]
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")
    cleaned_X = cleaned_X[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")

    missing_count = int(cleaned_X.isna().sum().sum())
    duplicates_removed = 0
    cleaned_y = y.copy() if y is not None else None

    if drop_duplicates:
        dup_mask = cleaned_X.duplicated(keep="first")
        duplicates_removed = int(dup_mask.sum())
        if duplicates_removed > 0:
            keep_mask = ~dup_mask
            cleaned_X = cleaned_X.loc[keep_mask].reset_index(drop=True)
            if cleaned_y is not None:
                cleaned_y = cleaned_y.loc[keep_mask].reset_index(drop=True)

    summary = {
        "dropped_id_columns": len(dropped_id_cols),
        "missing_values_detected": missing_count,
        "duplicates_removed": duplicates_removed,
        "rows_after_cleaning": int(len(cleaned_X)),
    }
    return cleaned_X, cleaned_y, summary


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train-test split (default 80% train / 20% test)."""
    X_ordered = X[FEATURE_NAMES].copy()
    return train_test_split(
        X_ordered,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_svm_pipeline(
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str | float = "scale",
    degree: int = 3,
    probability: bool = True,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build a leakage-free Scikit-learn Pipeline: Imputer -> StandardScaler -> SVC."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel=kernel,
                    C=C,
                    gamma=gamma,
                    degree=degree,
                    probability=probability,
                    random_state=random_state,
                ),
            ),
        ]
    )


def prepare_training_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run cleaning and stratified splitting in one reusable call."""
    cleaned_X, cleaned_y, clean_summary = clean_features(X, y, drop_duplicates=True)
    if cleaned_y is None:
        raise ValueError("Target series y cannot be None for training preparation.")

    X_train, X_test, y_train, y_test = split_data(
        cleaned_X, cleaned_y, test_size=test_size, random_state=random_state
    )
    return {
        "X_clean": cleaned_X,
        "y_clean": cleaned_y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "cleaning_summary": clean_summary,
    }
