"""Input validation helpers with plain-English messages for all 30 measurements."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from config import FEATURE_NAMES, FEATURE_STATS_PATH, FRIENDLY_FEATURE_LABELS


def load_feature_stats(stats_path: Path = FEATURE_STATS_PATH) -> dict[str, dict[str, float]]:
    """Load saved feature summary statistics for UI bounds and range checks."""
    if not stats_path.exists():
        from src.data_loader import compute_feature_stats, load_dataset

        _, X, _, _ = load_dataset(save_snapshot=False)
        return compute_feature_stats(X)
    with stats_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _display_name(feature_key: str) -> str:
    friendly = FRIENDLY_FEATURE_LABELS.get(feature_key, feature_key.title())
    return f"{friendly} ({feature_key})"


def validate_features(
    features: dict[str, Any],
    feature_stats: dict[str, dict[str, float]] | None = None,
) -> tuple[bool, list[str], list[str], dict[str, float]]:
    """Validate a dictionary of 30 tumor measurements.

    Returns
    -------
    tuple
        ``(is_valid, errors, warnings, cleaned_features)``
    """
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, float] = {}

    if not isinstance(features, dict):
        return False, ["Please provide all 30 measurements using the form."], [], {}

    stats = feature_stats if feature_stats is not None else load_feature_stats()

    missing = [name for name in FEATURE_NAMES if name not in features]
    if missing:
        friendly_missing = [FRIENDLY_FEATURE_LABELS.get(m, m) for m in missing[:5]]
        extra_note = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        errors.append(
            f"Missing {len(missing)} required measurement(s): {', '.join(friendly_missing)}{extra_note}."
        )

    for name in FEATURE_NAMES:
        if name not in features:
            continue
        raw_val = features[name]
        label = _display_name(name)
        if raw_val is None or raw_val == "":
            errors.append(f"'{label}' is empty. Please enter the value from your report.")
            continue
        if isinstance(raw_val, bool):
            errors.append(f"'{label}' must be a number.")
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"'{label}' must be a valid number (received '{raw_val}').")
            continue

        if math.isnan(val) or math.isinf(val):
            errors.append(f"'{label}' must be a valid finite number.")
            continue

        if val < 0:
            errors.append(f"'{label}' cannot be negative.")
            continue

        cleaned[name] = val

        # Soft warning when outside observed dataset range
        if name in stats:
            f_min = stats[name]["min"]
            f_max = stats[name]["max"]
            if val < f_min or val > f_max:
                warnings.append(
                    f"**{FRIENDLY_FEATURE_LABELS.get(name, name)}** ({val:.4g}) is outside the typical "
                    f"range seen by the tool ({f_min:.4g} – {f_max:.4g}). Please double-check your report."
                )

    is_valid = len(errors) == 0 and len(cleaned) == len(FEATURE_NAMES)
    return is_valid, errors, warnings, cleaned
