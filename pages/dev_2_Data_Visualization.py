"""Page 4: Advanced Interactive Data Visualization (EDA) Dashboard."""

from __future__ import annotations

import streamlit as st

from config import FEATURE_NAMES
from utils.ui import (
    cached_load_dataset,
    render_disclaimer,
    render_footer,
    render_observation,
    render_page_banner,
)
from utils.visualization import (
    plotly_class_distribution,
    plotly_correlation_heatmap,
    plotly_feature_distribution,
    plotly_feature_scatter,
    plotly_feature_violin,
    plotly_outlier_summary,
)

render_page_banner(
    "Interactive Exploratory Data Analysis",
    "Data Visualization",
    "Explore class balance, feature correlations, Benign vs Malignant comparisons, bivariate separation, and statistical outlier analysis using real dataset values.",
)
render_disclaimer()

df, X, y, _ = cached_load_dataset()

v_tab1, v_tab2, v_tab3, v_tab4, v_tab5 = st.tabs(
    [
        "Class Distribution",
        "Correlation Heatmap",
        "Feature Distributions",
        "Feature Comparison (2D)",
        "Outlier Analysis (IQR)",
    ]
)

with v_tab1:
    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.plotly_chart(plotly_class_distribution(df), width="stretch")
    with c2:
        st.markdown(
            """
            <div class="pro-card" style="margin-top:0.5rem;">
                <span class="card-pill">Class Balance Summary</span>
                <h4 class="pro-card-title">Why Stratification Matters</h4>
                <p class="pro-card-text">
                    The dataset contains <strong>357 Benign (62.7%)</strong> and
                    <strong>212 Malignant (37.3%)</strong> records—a moderate ~1.68:1 ratio.
                </p>
                <ul style="color:#475569; font-size:0.87rem; line-height:1.65; margin:0.5rem 0 0 1.1rem;">
                    <li>A naive classifier predicting only Benign would still score 62.7% accuracy.</li>
                    <li>Using <strong>stratified 80/20 splitting</strong> keeps the class ratio identical in both training and testing splits.</li>
                    <li>Evaluation therefore tracks <strong>Recall, Precision, F1-score, and ROC-AUC</strong> alongside Accuracy.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    render_observation(
        "Moderate class imbalance is handled through stratified cross-validation and ROC-AUC-guided hyperparameter selection."
    )

with v_tab2:
    corr_choice = st.radio(
        "Select feature group for correlation heatmap:",
        options=["Mean Features (10)", "Worst Features (10)", "Standard Error Features (10)"],
        horizontal=True,
    )
    if corr_choice.startswith("Mean"):
        corr_cols = FEATURE_NAMES[0:10]
        obs_msg = (
            "Geometric size features (`mean radius`, `mean perimeter`, `mean area`) show near-perfect positive correlation (r > 0.98). "
            "Shape irregularity features (`mean concavity`, `mean concave points`, `mean compactness`) form a second correlated cluster."
        )
    elif corr_choice.startswith("Worst"):
        corr_cols = FEATURE_NAMES[20:30]
        obs_msg = (
            "`worst radius`, `worst perimeter`, and `worst area` are strongly collinear (r > 0.97), reflecting tumor core size across the largest nuclei."
        )
    else:
        corr_cols = FEATURE_NAMES[10:20]
        obs_msg = (
            "Standard error metrics capture nucleus variability; `radius error`, `perimeter error`, and `area error` correlate closely while texture/smoothness errors vary independently."
        )
    st.plotly_chart(plotly_correlation_heatmap(df, corr_cols), width="stretch")
    render_observation(obs_msg)

with v_tab3:
    selected_feat = st.selectbox(
        "Choose a feature to inspect:",
        options=FEATURE_NAMES,
        index=FEATURE_NAMES.index("mean radius"),
    )
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        st.plotly_chart(plotly_feature_distribution(df, selected_feat), width="stretch")
    with d_col2:
        st.plotly_chart(plotly_feature_violin(df, selected_feat), width="stretch")

    ben_mean = float(df[df["target"] == 0][selected_feat].mean())
    mal_mean = float(df[df["target"] == 1][selected_feat].mean())
    ratio = mal_mean / ben_mean if ben_mean > 0 else 0.0
    render_observation(
        f"For `{selected_feat}`, the Malignant mean ({mal_mean:.4g}) is {ratio:.2f}× the Benign mean ({ben_mean:.4g}). "
        "Clear distribution shifts with limited overlap give the RBF SVM strong discriminative signal."
    )

with v_tab4:
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        x_feat = st.selectbox("X-Axis feature:", options=FEATURE_NAMES, index=FEATURE_NAMES.index("worst radius"))
    with s_col2:
        y_feat = st.selectbox("Y-Axis feature:", options=FEATURE_NAMES, index=FEATURE_NAMES.index("mean concave points"))

    st.plotly_chart(plotly_feature_scatter(df, x_feat, y_feat), width="stretch")
    corr_val = float(df[x_feat].corr(df[y_feat]))
    render_observation(
        f"Pearson correlation between `{x_feat}` and `{y_feat}` is **{corr_val:.3f}**. "
        "Notice how Benign (green) and Malignant (red) clusters separate smoothly—illustrating why "
        "a non-linear RBF boundary performs exceptionally well in higher dimensions."
    )

with v_tab5:
    out_fig, out_df = plotly_outlier_summary(df, FEATURE_NAMES)
    st.plotly_chart(out_fig, width="stretch")
    render_observation(
        "Standard error features (`area error`, `radius error`, `perimeter error`) exhibit the highest number of "
        "statistical outliers under the 1.5×IQR rule because extreme tumor irregularity produces right-skewed tails. "
        "Outliers are intentionally retained because extreme values can represent genuinely severe Malignant cases."
    )
    with st.expander("View Complete IQR Outlier Table (All 30 Features)", expanded=False):
        st.dataframe(out_df, width="stretch", hide_index=True)

render_footer()
