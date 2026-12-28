"""Page 5: Why This Result? — Plain-English SHAP explanation from the real model."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import FRIENDLY_FEATURE_DESCRIPTIONS, FRIENDLY_FEATURE_LABELS
from utils.ui import (
    cached_load_shap_artifacts,
    check_model_or_stop,
    render_disclaimer,
    render_footer,
    render_page_header,
)
from utils.visualization import plotly_friendly_shap_chart, plotly_shap_importance_bar

render_page_header(
    "Why This Result?",
    "See in plain language which measurements influenced the estimate the most—computed directly from the actual analysis engine.",
)
render_disclaimer()

if not check_model_or_stop():
    render_footer()
    st.stop()

latest_result = st.session_state.get("latest_result")
latest_record = st.session_state.get("latest_record", {})

if latest_result is not None and latest_result.get("shap_explanation") is not None:
    shap_exp = latest_result["shap_explanation"]
    contribs = shap_exp["contributions"].copy()

    st.success(
        f"Showing the real explanation for your latest result: "
        f"**{latest_result['predicted_label']}** "
        f"(Reference ID: **{latest_record.get('id', '—')}**)"
    )

    st.markdown('<div class="section-heading">Simple Summary</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="care-card"><p class="care-card-text">{shap_exp["explanation_text"]}</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Which Measurements Pushed the Result?</div>', unsafe_allow_html=True)
    st.plotly_chart(plotly_friendly_shap_chart(contribs, top_n=10), width="stretch")
    st.caption(
        "**How to read this chart:** Red bars pointing **right** pushed the estimate closer to "
        "**Malignant**. Green bars pointing **left** pushed the estimate closer to **Benign**. "
        "Longer bars had a bigger effect."
    )

    st.markdown('<div class="section-heading">Top 10 Measurements Explained</div>', unsafe_allow_html=True)
    top10 = contribs.head(10).copy()
    display_rows = [
        {
            "Measurement": FRIENDLY_FEATURE_LABELS.get(str(row["feature"]), str(row["feature"]).title()),
            "Your Value": round(float(row["feature_value"]), 4),
            "Effect": (
                "More likely Malignant" if float(row["shap_value"]) > 0
                else "More likely Benign" if float(row["shap_value"]) < 0
                else "Little effect"
            ),
            "Change (%)": f"{float(row['shap_value']) * 100:+.1f}%",
            "What It Measures": FRIENDLY_FEATURE_DESCRIPTIONS.get(str(row["feature"]), ""),
        }
        for _, row in top10.iterrows()
    ]
    st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Back to Prediction Result", width="stretch"):
            try:
                st.switch_page("pages/4_Prediction_Result.py")
            except Exception:
                st.info("Select **Prediction Result** from the left menu.")
    with c2:
        if st.button("Check Another Report", width="stretch"):
            try:
                st.switch_page("pages/3_Check_Your_Result.py")
            except Exception:
                st.info("Select **Check Your Result** from the left menu.")
else:
    st.info(
        "You haven't analyzed a report yet in this session. Enter your measurements on "
        "**Check Your Result** to see a personalized explanation for your own numbers."
    )
    if st.button("Go to Check Your Result", type="primary"):
        try:
            st.switch_page("pages/3_Check_Your_Result.py")
        except Exception:
            st.info("Select **Check Your Result** from the left menu.")

    st.markdown('<div class="section-heading">Measurements That Generally Matter Most (Reference Overview)</div>', unsafe_allow_html=True)
    st.caption(
        "Below is a general overview calculated from past anonymized research data—**not your personal result**. "
        "These are the measurements the tool tends to pay the most attention to overall."
    )
    try:
        artifacts = cached_load_shap_artifacts()
        imp_df = artifacts["importance_table"].copy()
        imp_df["feature"] = [
            FRIENDLY_FEATURE_LABELS.get(str(f), str(f).title()) for f in imp_df["feature"]
        ]
        st.plotly_chart(plotly_shap_importance_bar(imp_df, top_n=10), width="stretch")
    except FileNotFoundError:
        st.warning("Reference explanation data is not available yet.")

render_footer()
