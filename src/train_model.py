"""End-to-end training script for the Breast Cancer Diagnosis SVM classifier.

Usage (from project root):
    python -m src.train_model
"""

from __future__ import annotations

import json
import time

import joblib
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import (
    CV_FOLDS,
    FEATURE_NAMES,
    FEATURE_STATS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    SHAP_BACKGROUND_SIZE,
    SHAP_NSAMPLES_SUMMARY,
    SHAP_SUMMARY_SAMPLE_SIZE,
    SVM_PARAM_GRID,
    TEST_SIZE,
    ensure_directories,
)
from src.data_loader import compute_feature_stats, inspect_dataset, load_dataset
from src.evaluate_model import evaluate_model, save_evaluation_reports
from src.preprocessing import build_svm_pipeline, prepare_training_data
from src.shap_explainer import compute_and_save_shap_artifacts
from utils.visualization import export_static_figures


def train_and_save(
    compute_shap: bool = True,
    export_plots: bool = True,
) -> dict:
    """Run the full ML training, tuning, evaluation, SHAP, and artifact export pipeline."""
    start_time = time.perf_counter()
    ensure_directories()

    print("=" * 68)
    print("Breast Cancer Diagnosis Classifier — Training Pipeline")
    print("=" * 68)

    # 1. Load dataset and save clean snapshot
    df, X, y, source_name = load_dataset(save_snapshot=True)
    inspection = inspect_dataset(df, X, y)
    print(f"[1/6] Loaded dataset from: {source_name}")
    print(
        f"      Rows: {inspection['n_rows']} | Features: {inspection['n_features']} | "
        f"Missing: {inspection['total_missing_values']} | Duplicates: {inspection['duplicate_rows']}"
    )
    print(f"      Class distribution: {inspection['class_counts']}")

    # 2. Clean and split (stratified 80/20, random_state=42)
    prepared = prepare_training_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_train = prepared["X_train"]
    X_test = prepared["X_test"]
    y_train = prepared["y_train"]
    y_test = prepared["y_test"]
    print(
        f"[2/6] Stratified split complete -> Train: {len(X_train)} | Test: {len(X_test)} "
        f"(test_size={TEST_SIZE}, random_state={RANDOM_STATE})"
    )

    # Save feature statistics computed from training + dataset overview for UI bounds
    feature_stats = compute_feature_stats(prepared["X_clean"])
    with FEATURE_STATS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(feature_stats, fh, indent=2)

    # 3. Hyperparameter tuning with GridSearchCV + StratifiedKFold (no data leakage)
    pipeline = build_svm_pipeline(random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=SVM_PARAM_GRID,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    print(f"[3/6] Running GridSearchCV with {CV_FOLDS}-fold StratifiedKFold ...")
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_auc = float(grid_search.best_score_)

    # Also record RBF-specific best CV score for transparent comparison
    cv_results = grid_search.cv_results_
    kernel_best: dict[str, dict] = {}
    for idx, params in enumerate(cv_results["params"]):
        k = params["classifier__kernel"]
        score = float(cv_results["mean_test_score"][idx])
        if k not in kernel_best or score > kernel_best[k]["mean_cv_roc_auc"]:
            kernel_best[k] = {
                "mean_cv_roc_auc": score,
                "std_cv_roc_auc": float(cv_results["std_test_score"][idx]),
                "params": params,
            }

    print(f"      Best parameters: {best_params}")
    print(f"      Best CV ROC-AUC: {best_cv_auc:.4f}")

    # Save trained complete pipeline (Imputer + StandardScaler + SVC)
    joblib.dump(best_model, MODEL_PATH)
    print(f"      Saved complete pipeline to: {MODEL_PATH}")

    # 4. Evaluate on unseen test set
    extra_metadata = {
        "dataset_source": source_name,
        "dataset_inspection": inspection,
        "cleaning_summary": prepared["cleaning_summary"],
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "best_params": best_params,
        "best_cv_roc_auc": best_cv_auc,
        "kernel_comparison": kernel_best,
        "feature_order": list(FEATURE_NAMES),
        "training_seconds": None,  # filled right before save
    }
    metrics, report_str = evaluate_model(best_model, X_test, y_test, extra_metadata=extra_metadata)
    print("[4/6] Evaluation on unseen test set:")
    print(f"      Accuracy     : {metrics['accuracy']:.4f}")
    print(f"      Precision    : {metrics['precision']:.4f}")
    print(f"      Recall       : {metrics['recall']:.4f}")
    print(f"      Specificity  : {metrics['specificity']:.4f}")
    print(f"      F1-Score     : {metrics['f1_score']:.4f}")
    print(f"      ROC-AUC      : {metrics['roc_auc']:.4f}")

    # 5. Compute SHAP KernelExplainer artifacts
    shap_artifacts = None
    if compute_shap:
        print(
            f"[5/6] Computing genuine SHAP KernelExplainer values "
            f"(bg={SHAP_BACKGROUND_SIZE}, test_sample={SHAP_SUMMARY_SAMPLE_SIZE}, "
            f"nsamples={SHAP_NSAMPLES_SUMMARY}) ..."
        )
        shap_artifacts = compute_and_save_shap_artifacts(
            model=best_model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            background_size=SHAP_BACKGROUND_SIZE,
            sample_size=SHAP_SUMMARY_SAMPLE_SIZE,
            nsamples=SHAP_NSAMPLES_SUMMARY,
        )
        top_5 = shap_artifacts["importance_table"].head(5)["feature"].tolist()
        print(f"      Top 5 SHAP features: {', '.join(top_5)}")
    else:
        print("[5/6] Skipping SHAP computation.")

    # Save metrics after recording runtime
    elapsed = round(time.perf_counter() - start_time, 2)
    metrics["training_seconds"] = elapsed
    save_evaluation_reports(metrics, report_str)

    # 6. Export high-res static visualizations
    if export_plots and shap_artifacts is not None:
        print("[6/6] Exporting static visualization PNGs to assets/images/ ...")
        saved_plots = export_static_figures(df, metrics, shap_artifacts)
        print(f"      Exported {len(saved_plots)} charts.")
    else:
        print("[6/6] Skipping static chart export.")

    print("=" * 68)
    print(f"Training pipeline completed successfully in {elapsed:.2f}s.")
    print("=" * 68)
    return {
        "model": best_model,
        "metrics": metrics,
        "report": report_str,
        "shap_artifacts": shap_artifacts,
    }


if __name__ == "__main__":
    train_and_save()
