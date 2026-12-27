"""Dataset loading and inspection utilities for the Wisconsin Breast Cancer dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import load_breast_cancer

from config import (
    DATASET_CSV_PATH,
    FEATURE_NAMES,
    LABEL_MAP,
    LABEL_SHORT_MAP,
    UCI_DATA_PATH,
    ensure_directories,
)

# Column order of the raw UCI Breast Cancer Wisconsin (Diagnostic) wdbc.data file
UCI_COLUMNS: list[str] = ["id", "diagnosis", *FEATURE_NAMES]


def _load_from_uci_file(uci_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load the dataset from a local copy of the raw UCI wdbc.data file."""
    raw_df = pd.read_csv(uci_path, header=None, names=UCI_COLUMNS)
    # Remove non-predictive ID column
    if "id" in raw_df.columns:
        raw_df = raw_df.drop(columns=["id"])

    # Convert M/B strings to numerical labels: Benign (B) = 0, Malignant (M) = 1
    diagnosis_clean = raw_df["diagnosis"].astype(str).str.strip().str.upper()
    y = diagnosis_clean.map({"B": 0, "M": 1})
    if y.isna().any():
        raise ValueError("Unexpected diagnosis labels found in UCI dataset file.")
    y = y.astype(int)
    y.name = "target"

    X = raw_df[FEATURE_NAMES].copy()
    df = X.copy()
    df["target"] = y
    df["diagnosis"] = y.map(LABEL_MAP)
    df["diagnosis_code"] = y.map(LABEL_SHORT_MAP)
    return df, X, y


def _load_from_sklearn() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load the dataset from scikit-learn's built-in Wisconsin Diagnostic dataset."""
    bunch = load_breast_cancer(as_frame=True)
    raw_X = bunch.data.copy()

    # Enforce canonical feature order
    X = raw_X[FEATURE_NAMES].copy()

    # Scikit-learn encodes: 0 = malignant, 1 = benign.
    # Remap to medically intuitive convention: 0 = Benign (B), 1 = Malignant (M).
    raw_y = bunch.target.copy()
    y = (raw_y == 0).astype(int)
    y.name = "target"

    df = X.copy()
    df["target"] = y
    df["diagnosis"] = y.map(LABEL_MAP)
    df["diagnosis_code"] = y.map(LABEL_SHORT_MAP)
    return df, X, y


def load_dataset(
    save_snapshot: bool = False,
    prefer_uci_file: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, str]:
    """Load the Wisconsin Breast Cancer Diagnostic dataset.

    Prefers a local raw UCI ``wdbc.data`` file when present and valid; otherwise
    falls back seamlessly to ``sklearn.datasets.load_breast_cancer``.

    Returns
    -------
    tuple
        ``(df, X, y, source_name)`` where:
        - ``df`` contains all 30 features plus ``target``, ``diagnosis``, ``diagnosis_code``
        - ``X`` contains only the 30 numerical features in canonical order
        - ``y`` is the integer target series (0 = Benign, 1 = Malignant)
        - ``source_name`` describes where the data was loaded from
    """
    ensure_directories()

    if prefer_uci_file and UCI_DATA_PATH.exists():
        df, X, y = _load_from_uci_file(UCI_DATA_PATH)
        source_name = f"UCI local file ({UCI_DATA_PATH.name})"
    else:
        df, X, y = _load_from_sklearn()
        source_name = "scikit-learn load_breast_cancer (UCI Wisconsin Diagnostic)"

    if save_snapshot:
        df.to_csv(DATASET_CSV_PATH, index=False)

    return df, X, y, source_name


def inspect_dataset(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Compute structural inspection metrics for the loaded dataset."""
    missing_by_col = X.isna().sum()
    missing_cols = {k: int(v) for k, v in missing_by_col.items() if v > 0}
    class_counts = {LABEL_MAP[int(k)]: int(v) for k, v in y.value_counts().sort_index().items()}

    return {
        "n_rows": int(df.shape[0]),
        "n_total_columns": int(df.shape[1]),
        "n_features": int(X.shape[1]),
        "total_missing_values": int(missing_by_col.sum()),
        "missing_by_column": missing_cols,
        "duplicate_rows": int(X.duplicated().sum()),
        "class_counts": class_counts,
        "class_percentages": {
            label: round(count / len(y) * 100, 2) for label, count in class_counts.items()
        },
        "feature_names": list(X.columns),
    }


def compute_feature_stats(X: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute summary statistics per feature for validation and UI input controls."""
    stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_NAMES:
        series = X[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        col_min = float(series.min())
        col_max = float(series.max())
        col_mean = float(series.mean())
        col_std = float(series.std())
        col_median = float(series.median())

        # Generous valid bounds for input controls while keeping values physically positive
        span = max(col_max - col_min, 1e-6)
        ui_min = max(0.0, col_min - 0.15 * span)
        ui_max = col_max + 0.35 * span

        stats[col] = {
            "min": col_min,
            "max": col_max,
            "mean": col_mean,
            "std": col_std,
            "median": col_median,
            "q1": q1,
            "q3": q3,
            "ui_min": float(round(ui_min, 6)),
            "ui_max": float(round(ui_max, 6)),
        }
    return stats
