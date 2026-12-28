"""Page 2: Simple Step-by-Step Guide & Plain-English Input Dictionary."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    FRIENDLY_FEATURE_DESCRIPTIONS,
    FRIENDLY_FEATURE_GROUPS,
    FRIENDLY_FEATURE_LABELS,
)
from utils.ui import render_disclaimer, render_footer, render_page_header

render_page_header(
    "How to Use This Tool",
    "Follow these six simple steps to enter your lab measurements, understand your result, and download your summary report.",
)
render_disclaimer()

# 6 Clear Step Cards
st.markdown('<div class="section-heading">Step-by-Step Guide</div>', unsafe_allow_html=True)
steps = [
    ("1", "Open Check Your Result", "Click **Check Your Result** in the left menu (or press Start Analysis on the Home page)."),
    ("2", "Enter the Required Measurements", "Copy all 30 numerical measurements carefully from your medical lab report. Do not guess missing numbers."),
    ("3", "Click Analyze", "The tool checks that every number is valid and complete, then runs the analysis in a couple of seconds."),
    ("4", "View the Prediction", "You will see whether the measurements look closer to **Benign** or **Malignant**, along with percentages."),
    ("5", "Understand the Explanation", "Open **Why This Result?** to see which measurements pushed the estimate toward Benign or Malignant."),
    ("6", "Download the Report", "Click **Download PDF Report** to save a clean summary you can discuss with your healthcare provider."),
]

row1 = st.columns(3)
row2 = st.columns(3)
for col, (num, title, desc) in zip([*row1, *row2], steps):
    with col:
        st.markdown(
            f'<div class="care-card">'
            f'<div class="step-num">{num}</div>'
            f'<h4 class="care-card-title">{title}</h4>'
            f'<p class="care-card-text">{desc}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.info(
    "**Important Reminder:** All 30 inputs come from a specialized fine-needle biopsy laboratory "
    "report. If you do not have these numbers, please ask your doctor or lab before using this tool."
)

# Plain-English guide to all 30 inputs
st.markdown('<div class="section-heading">What Do the 30 Measurements Mean?</div>', unsafe_allow_html=True)
st.write(
    "Lab reports group the cell measurements into three sets of 10. Expand any group below "
    "to see what each measurement means in everyday language."
)

tabs = st.tabs([g[0] for g in FRIENDLY_FEATURE_GROUPS])
for tab, (group_title, group_desc, feature_keys) in zip(tabs, FRIENDLY_FEATURE_GROUPS):
    with tab:
        st.caption(group_desc)
        rows = [
            {
                "Simple Name": FRIENDLY_FEATURE_LABELS[k],
                "Label on Lab Report": k,
                "Simple Meaning": FRIENDLY_FEATURE_DESCRIPTIONS[k],
            }
            for k in feature_keys
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

st.write("")
if st.button("Go to Check Your Result", type="primary"):
    try:
        st.switch_page("pages/3_Check_Your_Result.py")
    except Exception:
        st.info("Select **Check Your Result** from the left menu.")

render_footer()
