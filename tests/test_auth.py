"""Unit tests for salted password authentication, Demo User seeding & registration."""

from __future__ import annotations

import json
from pathlib import Path

from config import DEMO_USER_EMAIL, DEMO_USER_NAME
from src.auth import authenticate_user, ensure_demo_user, register_user
from src.data_loader import load_dataset
from src.history_manager import load_history, save_prediction_record
from src.prediction import predict_diagnosis
from src.preprocessing import prepare_training_data


def test_demo_user_seeded_without_plaintext_password(tmp_path: Path):
    users_file = tmp_path / "users.json"
    demo = ensure_demo_user(users_file)

    assert demo["name"] == DEMO_USER_NAME
    assert demo["email"] == DEMO_USER_EMAIL
    assert demo["is_demo"] is True

    raw_text = users_file.read_text(encoding="utf-8")
    assert "Demo@123" not in raw_text, "Plaintext password must NEVER be stored!"
    stored = json.loads(raw_text)
    record = stored[DEMO_USER_EMAIL]
    assert "salt" in record and "password_hash" in record
    assert len(record["password_hash"]) == 64

    # Authenticate successfully
    ok, msg, user = authenticate_user(DEMO_USER_EMAIL, "Demo@123", users_file)
    assert ok is True
    assert user is not None and user["name"] == "Demo User"
    assert "password_hash" not in user and "salt" not in user

    # Wrong password rejected
    ok_bad, _, user_bad = authenticate_user(DEMO_USER_EMAIL, "WrongPass", users_file)
    assert ok_bad is False
    assert user_bad is None


def test_registration_and_history_isolation(tmp_path: Path):
    users_file = tmp_path / "users.json"
    hist_file = tmp_path / "history.json"

    # Reject invalid registration attempts
    ok, _, _ = register_user("A", "bad-email", "123", "456", users_file)
    assert ok is False

    # Valid registration
    ok, _, alice = register_user("Alice Reader", "alice@example.com", "SafePass1!", "SafePass1!", users_file)
    assert ok is True and alice is not None
    assert "SafePass1!" not in users_file.read_text(encoding="utf-8")

    # Duplicate email rejected
    ok_dup, _, _ = register_user("Alice Two", "ALICE@example.com", "Another1!", "Another1!", users_file)
    assert ok_dup is False

    # Verify history isolation between Demo User and Alice
    _, X, y, _ = load_dataset(save_snapshot=False)
    prep = prepare_training_data(X, y)
    b_row = prep["X_test"].loc[prep["y_test"][prep["y_test"] == 0].index[0]].to_dict()
    m_row = prep["X_test"].loc[prep["y_test"][prep["y_test"] == 1].index[0]].to_dict()

    rec_demo = save_prediction_record(predict_diagnosis(b_row, include_shap=False), owner_id=f"user:{DEMO_USER_EMAIL}", history_path=hist_file)
    rec_alice = save_prediction_record(predict_diagnosis(m_row, include_shap=False), owner_id="user:alice@example.com", history_path=hist_file)

    demo_hist = load_history(f"user:{DEMO_USER_EMAIL}", hist_file)
    alice_hist = load_history("user:alice@example.com", hist_file)
    assert [r["id"] for r in demo_hist] == [rec_demo["id"]]
    assert [r["id"] for r in alice_hist] == [rec_alice["id"]]
