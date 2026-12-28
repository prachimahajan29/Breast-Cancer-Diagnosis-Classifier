"""Page 3: Interactive Dataset Explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import COLORS, FEATURE_DESCRIPTIONS, FEATURE_NAMES
from src.data_loader import inspect_dataset
from utils.ui import (
    cached_load_dataset,
    render_disclaimer,
    render_footer,
    render_kpi_card,
    render_observation,
    render_page_banner,
)

render_page_banner(
    "Data Inspection & Quality Audit",
    "Dataset Explorer",
    "Inspect actual records, data types, missing values, duplicate checks, and detailed descriptive statistics across all 30 diagnostic features.",
)
render_disclaimer()

df, X, y, source_name = cached_load_dataset()
info = inspect_dataset(df, X, y)

# Overview KPI row
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Total Rows", f"{info['n_rows']:,}", "Tumor biopsy records", accent=COLORS["navy"])
with k2:
    render_kpi_card("Total Columns", f"{info['n_total_columns']}", "30 features + 3 target cols", accent=COLORS["sky"])
with k3:
    render_kpi_card("Missing Values", f"{info['total_missing_values']}", "Zero nulls detected", accent=COLORS["benign"])
with k4:
    render_kpi_card("Duplicate Rows", f"{info['duplicate_rows']}", "Clean unique records", accent=COLORS["primary"])
with k5:
    render_kpi_card("Benign / Malignant", f"{info['class_counts']['Benign']} / {info['class_counts']['Malignant']}", "62.7% vs 37.3%", accent=COLORS["primary_light"])

st.caption(f"Loaded from: **{source_name}**")

tab_preview, tab_schema, tab_missing, tab_stats = st.tabs(
    ["Dataset Preview", "Data Types & Schema", "Missing & Duplicate Audit", "Feature Statistics"]
)

with tab_preview:
    f_col1, f_col2, f_col3 = st.columns([1.2, 1.4, 1])
    with f_col1:
        diag_filter = st.multiselect(
            "Filter by diagnosis:",
            options=["Benign", "Malignant"],
            default=["Benign", "Malignant"],
        )
    with f_col2:
        group_filter = st.selectbox(
            "Column view:",
            options=["All Columns (33)", "Mean Features (10)", "Standard Error Features (10)", "Worst Features (10)"],
        )
    with f_col3:
        n_rows_show = st.slider("Rows to display:", min_value=10, max_value=len(df), value=25, step=5)

    filtered_df = df[df["diagnosis"].isin(diag_filter)] if diag_filter else df.iloc[0:0]
    if group_filter.startswith("Mean"):
        display_cols = ["diagnosis", "diagnosis_code", *FEATURE_NAMES[0:10]]
    elif group_filter.startswith("Standard"):
        display_cols = ["diagnosis", "diagnosis_code", *FEATURE_NAMES[10:20]]
    elif group_filter.startswith("Worst"):
        display_cols = ["diagnosis", "diagnosis_code", *FEATURE_NAMES[20:30]]
    else:
        display_cols = ["diagnosis", "diagnosis_code", "target", *FEATURE_NAMES]

    st.dataframe(filtered_df[display_cols].head(n_rows_show), width="stretch")

    csv_bytes = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="wisconsin_breast_cancer_filtered.csv",
        mime="text/csv",
    )

with tab_schema:
    schema_rows = []
    for col in df.columns:
        schema_rows.append(
            {
                "Column": col,
                "Data Type": str(df[col].dtype),
                "Non-Null Count": int(df[col].notna().sum()),
                "Unique Values": int(df[col].nunique()),
                "Description": FEATURE_DESCRIPTIONS.get(
                    col,
                    "Encoded target (0=Benign, 1=Malignant)" if col == "target"
                    else "Diagnosis text label" if col == "diagnosis"
                    else "Diagnosis short code (B/M)",
                ),
            }
        )
    st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

with tab_missing:
    m_rows = [
        {
            "Feature": col,
            "Missing Count": int(X[col].isna().sum()),
            "Missing %": round(float(X[col].isna().mean() * 100), 2),
            "Status": "Clean" if int(X[col].isna().sum()) == 0 else "Needs Imputation",
        }
        for col in FEATURE_NAMES
    ]
    st.dataframe(pd.DataFrame(m_rows), width="stretch", hide_index=True)
    render_observation(
        "All 30 numerical features contain 0 missing values and 0 duplicate rows. "
        "Even so, our Scikit-learn Pipeline includes a median SimpleImputer fitted strictly "
        "on training folds so the workflow handles unexpected missing entries safely without data leakage."
    )

with tab_stats:
    stat_mode = st.radio(
        "Compute statistics for:",
        options=["All Samples (569)", "Benign Only (357)", "Malignant Only (212)"],
        horizontal=True,
    )
    if stat_mode.startswith("Benign"):
        sub_X = df[df["target"] == 0][FEATURE_NAMES]
    elif stat_mode.startswith("Malignant"):
        sub_X = df[df["target"] == 1][FEATURE_NAMES]
    else:
        sub_X = X[FEATURE_NAMES]

    desc = sub_X.describe(percentiles=[0.25, 0.5, 0.75]).T
    desc.columns = ["Count", "Mean", "Std Dev", "Min", "Q1 (25%)", "Median", "Q3 (75%)", "Max"]
    st.dataframe(desc.style.format("{:.4f}"), width="stretch")

    render_observation(
        "Features span dramatically different numeric scales—for example, `worst area` reaches "
        "values above 4,000 while `fractal dimension error` sits around 0.003. This is why "
        "`StandardScaler` inside the SVM Pipeline is essential before distance-based kernel modeling."
    )

render_footer()
