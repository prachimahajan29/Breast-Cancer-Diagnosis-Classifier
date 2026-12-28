"""Page 7: Premium Model Performance Analytics Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import COLORS, METRIC_EXPLANATIONS
from utils.ui import (
    cached_load_metrics,
    cached_load_report,
    check_model_or_stop,
    render_disclaimer,
    render_footer,
    render_kpi_card,
    render_observation,
    render_page_banner,
)
from utils.visualization import (
    plotly_confusion_matrix,
    plotly_kernel_comparison,
    plotly_pr_curve,
    plotly_roc_curve,
)

render_page_banner(
    "Unseen Test Set Evaluation & Cross-Validation",
    "Model Performance Analytics",
    "Actual metrics, confusion matrix, ROC/PR curves, GridSearchCV kernel benchmarks, and full classification report—computed strictly on held-out test data.",
)
render_disclaimer()

if not check_model_or_stop():
    render_footer()
    st.stop()

try:
    metrics = cached_load_metrics()
    report_txt = cached_load_report()
except FileNotFoundError as exc:
    st.error(str(exc))
    render_footer()
    st.stop()

# Metric KPI Row
k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    render_kpi_card("Accuracy", f"{metrics['accuracy'] * 100:.2f}%", "Overall correct", accent=COLORS["navy"])
with k2:
    render_kpi_card("Precision", f"{metrics['precision'] * 100:.2f}%", "Malignant class", accent=COLORS["sky"])
with k3:
    render_kpi_card("Recall (Sens.)", f"{metrics['recall'] * 100:.2f}%", "Cancer detection", accent=COLORS["benign"])
with k4:
    render_kpi_card("Specificity", f"{metrics['specificity'] * 100:.2f}%", "Benign accuracy", accent=COLORS["primary"])
with k5:
    render_kpi_card("F1-Score", f"{metrics['f1_score']:.4f}", "Precision / Recall", accent="#6366F1")
with k6:
    render_kpi_card("ROC-AUC", f"{metrics['roc_auc']:.4f}", f"AP: {metrics['average_precision']:.4f}", accent=COLORS["primary_light"])

st.write("")

# Confusion Matrix + ROC Curve
c1, c2 = st.columns(2)
with c1:
    cm = metrics["confusion_matrix"]
    st.plotly_chart(plotly_confusion_matrix(cm["matrix"], cm["labels"]), width="stretch")
    render_observation(
        f"Out of {metrics['test_samples']} unseen test records: **TN = {cm['tn']}** Benign correctly classified, "
        f"**TP = {cm['tp']}** Malignant detected, **FP = {cm['fp']}** false alarms, and **FN = {cm['fn']}** missed Malignant cases."
    )

with c2:
    st.plotly_chart(
        plotly_roc_curve(metrics["roc_curve"]["fpr"], metrics["roc_curve"]["tpr"], metrics["roc_auc"]),
        width="stretch",
    )
    render_observation(
        f"The SVM achieves an AUC of **{metrics['roc_auc']:.4f}**, meaning it ranks a randomly selected Malignant tumor "
        "above a randomly selected Benign tumor over 99.5% of the time across thresholds."
    )

# PR Curve + Kernel Comparison
p1, p2 = st.columns([1.05, 1])
with p1:
    st.plotly_chart(
        plotly_pr_curve(metrics["pr_curve"]["recall"], metrics["pr_curve"]["precision"], metrics["average_precision"]),
        width="stretch",
    )
with p2:
    kernel_comp = metrics.get("kernel_comparison", {})
    if kernel_comp:
        st.plotly_chart(plotly_kernel_comparison(kernel_comp), width="stretch")

# Tuned Pipeline Summary & Kernel Table
st.markdown('<div class="section-heading">Training Configuration &amp; Hyperparameter Tuning</div>', unsafe_allow_html=True)
t1, t2 = st.columns([1.15, 1])
with t1:
    if kernel_comp:
        rows = [
            {
                "Kernel": k.upper(),
                "Mean CV ROC-AUC": info["mean_cv_roc_auc"],
                "Std Dev": info["std_cv_roc_auc"],
                "Best C": str(info["params"].get("classifier__C", "N/A")),
                "Gamma / Degree": str(
                    info["params"].get("classifier__gamma", f"deg={info['params'].get('classifier__degree', '-')}")
                ),
            }
            for k, info in kernel_comp.items()
        ]
        comp_df = pd.DataFrame(rows).sort_values("Mean CV ROC-AUC", ascending=False)
        st.dataframe(
            comp_df.style.format({"Mean CV ROC-AUC": "{:.4f}", "Std Dev": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )

with t2:
    bp = metrics.get("best_params", {})
    st.markdown(
        f"""
        <div class="pro-card">
            <span class="card-pill">Selected Pipeline</span>
            <h4 class="pro-card-title">Tuned Support Vector Machine</h4>
            <p class="pro-card-text">
                <strong>Pipeline:</strong> Median Imputer → StandardScaler → SVC(probability=True)<br>
                <strong>Best Hyperparameters:</strong> <code>{bp}</code><br>
                <strong>Train / Test Size:</strong> {metrics.get('train_samples')} train / {metrics.get('test_samples')} test (stratified)<br>
                <strong>Cross-Validation:</strong> {metrics.get('cv_folds')}-fold StratifiedKFold<br>
                <strong>Best Mean CV ROC-AUC:</strong> {metrics.get('best_cv_roc_auc', 0):.4f}<br>
                <strong>Training Time:</strong> {metrics.get('training_seconds', 'N/A')}s
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Full Classification Report & Metric Explanations
rep_tab1, rep_tab2 = st.tabs(["Classification Report", "Understanding Each Metric"])
with rep_tab1:
    st.code(report_txt, language="text")
with rep_tab2:
    mc = st.columns(2)
    for idx, (name, desc) in enumerate(METRIC_EXPLANATIONS.items()):
        with mc[idx % 2]:
            st.markdown(
                f'<div class="pro-card"><h4 class="pro-card-title">{name}</h4>'
                f'<p class="pro-card-text">{desc}</p></div>',
                unsafe_allow_html=True,
            )

render_footer()
