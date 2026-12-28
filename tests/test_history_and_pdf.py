"""Unit tests for private per-user prediction history isolation and PDF report generation."""

from __future__ import annotations

from pathlib import Path

from src.data_loader import load_dataset
from src.evaluate_model import load_evaluation_metrics
from src.history_manager import (
    clear_history,
    delete_history_record,
    get_history_summary,
    history_to_dataframe,
    load_history,
    save_prediction_record,
)
from src.prediction import predict_diagnosis
from src.preprocessing import prepare_training_data
from src.report_generator import generate_prediction_pdf


def test_history_privacy_isolation_and_crud(tmp_path: Path):
    hist_file = tmp_path / "private_history.json"
    user_a = "session:alice-1111"
    user_b = "session:bob-2222"

    assert load_history(user_a, hist_file) == []
    assert load_history(user_b, hist_file) == []

    _, X, y, _ = load_dataset(save_snapshot=False)
    prepared = prepare_training_data(X, y)
    X_test, y_test = prepared["X_test"], prepared["y_test"]

    b_row = X_test.loc[y_test[y_test == 0].index[0]].to_dict()
    m_row = X_test.loc[y_test[y_test == 1].index[0]].to_dict()

    rec_a = save_prediction_record(predict_diagnosis(b_row, include_shap=False), owner_id=user_a, history_path=hist_file)
    rec_b = save_prediction_record(predict_diagnosis(m_row, include_shap=False), owner_id=user_b, history_path=hist_file)

    # Strict isolation: User A only sees A, User B only sees B
    a_records = load_history(user_a, hist_file)
    b_records = load_history(user_b, hist_file)
    assert [r["id"] for r in a_records] == [rec_a["id"]]
    assert [r["id"] for r in b_records] == [rec_b["id"]]

    # User A cannot delete User B's record
    assert delete_history_record(rec_b["id"], owner_id=user_a, history_path=hist_file) is False
    assert len(load_history(user_b, hist_file)) == 1

    # Clearing User A leaves User B untouched
    removed = clear_history(user_a, history_path=hist_file)
    assert removed == 1
    assert load_history(user_a, hist_file) == []
    assert len(load_history(user_b, hist_file)) == 1

    # Summaries & DataFrame export
    summary_b = get_history_summary(load_history(user_b, hist_file))
    assert summary_b["total"] == 1
    assert summary_b["malignant"] == 1
    df_b = history_to_dataframe(load_history(user_b, hist_file))
    assert len(df_b) == 1
    assert "Report ID" in df_b.columns


def test_generate_prediction_pdf_with_shap(tmp_path: Path):
    hist_file = tmp_path / "pdf_hist.json"
    user_id = "session:pdf-test"
    _, X, y, _ = load_dataset(save_snapshot=False)
    prepared = prepare_training_data(X, y)
    X_test, y_test = prepared["X_test"], prepared["y_test"]

    m_row = X_test.loc[y_test[y_test == 1].index[0]].to_dict()
    result = predict_diagnosis(m_row, include_shap=True, nsamples=80)
    rec = save_prediction_record(result, owner_id=user_id, history_path=hist_file)
    metrics = load_evaluation_metrics()

    pdf_bytes = generate_prediction_pdf(rec, metrics=metrics)
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 40_000
