"""Private local prediction history manager with strict per-user isolation."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import FEATURE_NAMES, FRIENDLY_FEATURE_LABELS, HISTORY_PATH, ensure_directories

_OWNER_SALT = "bcc-private-history-v1:"


def hash_owner_id(owner_id: str) -> str:
    """Hash a user's private session ID or passcode so raw keys are never stored."""
    cleaned = str(owner_id).strip()
    if not cleaned:
        raise ValueError("A non-empty owner_id is required for private history access.")
    return hashlib.sha256((_OWNER_SALT + cleaned).encode("utf-8")).hexdigest()


def _read_all_records(history_path: Path = HISTORY_PATH) -> list[dict[str, Any]]:
    if not history_path.exists():
        return []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _write_all_records(records: list[dict[str, Any]], history_path: Path = HISTORY_PATH) -> None:
    ensure_directories()
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def load_history(
    owner_id: str,
    history_path: Path = HISTORY_PATH,
) -> list[dict[str, Any]]:
    """Return ONLY the records belonging to the specified private owner_id (newest first)."""
    if not owner_id or not str(owner_id).strip():
        return []
    target_hash = hash_owner_id(owner_id)
    all_records = _read_all_records(history_path)
    return [r for r in all_records if r.get("owner_hash") == target_hash]


def save_prediction_record(
    result: dict[str, Any],
    owner_id: str,
    input_source: str = "Medical Report Entry",
    history_path: Path = HISTORY_PATH,
    max_records_per_user: int = 100,
) -> dict[str, Any]:
    """Save a prediction privately under the hashed owner_id (never stores names/emails)."""
    if not owner_id or not str(owner_id).strip():
        raise ValueError("A private owner_id is required to save prediction history.")

    target_hash = hash_owner_id(owner_id)
    all_records = _read_all_records(history_path)

    top_contributors: list[dict[str, Any]] = []
    explanation_text = ""
    expected_value = None
    shap_exp = result.get("shap_explanation")
    if shap_exp is not None:
        explanation_text = str(shap_exp.get("explanation_text", ""))
        expected_value = float(shap_exp.get("expected_value", 0.0))
        contrib_df = shap_exp.get("contributions")
        if isinstance(contrib_df, pd.DataFrame):
            for _, row in contrib_df.head(10).iterrows():
                feat_key = str(row["feature"])
                top_contributors.append(
                    {
                        "feature": feat_key,
                        "friendly_label": FRIENDLY_FEATURE_LABELS.get(feat_key, feat_key.title()),
                        "feature_value": float(row["feature_value"]),
                        "shap_value": float(row["shap_value"]),
                        "direction": str(row["direction"]),
                    }
                )

    top_driver = (
        top_contributors[0]["friendly_label"]
        if top_contributors
        else "Explanation not generated"
    )

    record: dict[str, Any] = {
        "id": uuid.uuid4().hex[:8].upper(),
        "owner_hash": target_hash,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source_type": input_source,
        "predicted_class": int(result["predicted_class"]),
        "predicted_label": str(result["predicted_label"]),
        "predicted_code": str(result["predicted_code"]),
        "benign_probability": round(float(result["benign_probability"]), 6),
        "malignant_probability": round(float(result["malignant_probability"]), 6),
        "top_driver": top_driver,
        "expected_value": expected_value,
        "explanation_text": explanation_text,
        "top_contributors": top_contributors,
        "features": {
            col: round(float(result["input_features"][col]), 6) for col in FEATURE_NAMES
        },
    }

    # Keep user records capped without touching any other user's records
    other_records = [r for r in all_records if r.get("owner_hash") != target_hash]
    user_records = [record, *[r for r in all_records if r.get("owner_hash") == target_hash]]
    user_records = user_records[:max_records_per_user]
    _write_all_records(user_records + other_records, history_path)
    return record


def delete_history_record(
    record_id: str,
    owner_id: str,
    history_path: Path = HISTORY_PATH,
) -> bool:
    """Delete a single record ONLY if it belongs to the specified private owner_id."""
    if not owner_id or not str(owner_id).strip():
        return False
    target_hash = hash_owner_id(owner_id)
    all_records = _read_all_records(history_path)
    remaining = [
        r for r in all_records if not (r.get("id") == record_id and r.get("owner_hash") == target_hash)
    ]
    if len(remaining) == len(all_records):
        return False
    _write_all_records(remaining, history_path)
    return True


def clear_history(owner_id: str, history_path: Path = HISTORY_PATH) -> int:
    """Clear ONLY the records owned by the specified private owner_id."""
    if not owner_id or not str(owner_id).strip():
        return 0
    target_hash = hash_owner_id(owner_id)
    all_records = _read_all_records(history_path)
    remaining = [r for r in all_records if r.get("owner_hash") != target_hash]
    removed = len(all_records) - len(remaining)
    _write_all_records(remaining, history_path)
    return removed


def get_history_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary counts for the current user's private records."""
    total = len(records)
    benign = sum(1 for r in records if int(r.get("predicted_class", -1)) == 0)
    malignant = sum(1 for r in records if int(r.get("predicted_class", -1)) == 1)
    return {
        "total": total,
        "benign": benign,
        "malignant": malignant,
        "latest_timestamp": records[0]["timestamp"] if records else "No checks yet",
    }


def history_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert private history records into a clean, non-technical display table."""
    if not records:
        return pd.DataFrame(
            columns=[
                "Report ID",
                "Date & Time",
                "Result",
                "Benign Chance (%)",
                "Malignant Chance (%)",
                "Biggest Factor",
            ]
        )
    rows = [
        {
            "Report ID": r["id"],
            "Date & Time": r["timestamp"],
            "Result": r["predicted_label"],
            "Benign Chance (%)": round(float(r["benign_probability"]) * 100, 1),
            "Malignant Chance (%)": round(float(r["malignant_probability"]) * 100, 1),
            "Biggest Factor": r.get("top_driver", "—"),
        }
        for r in records
    ]
    return pd.DataFrame(rows)
