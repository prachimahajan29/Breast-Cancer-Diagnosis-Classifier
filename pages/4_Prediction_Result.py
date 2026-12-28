"""Page 4: Clear, calm Prediction Result view for ordinary users."""

from __future__ import annotations

import streamlit as st

from config import COLORS
from utils.ui import (
    render_disclaimer,
    render_footer,
    render_kpi_card,
    render_page_header,
)
from utils.visualization import plotly_probability_bar

render_page_header(
    "Prediction Result",
    "Review your estimate, see what it means in plain language, and download a clean PDF report to share with your doctor.",
)

result = st.session_state.get("latest_result")
record = st.session_state.get("latest_record", {})
pdf_bytes = st.session_state.get("latest_pdf_bytes")

if result is None:
    st.info(
        "No result to display yet. Please enter your laboratory measurements on "
        "**Check Your Result** and click **Analyze**."
    )
    if st.button("Go to Check Your Result", type="primary"):
        try:
            st.switch_page("pages/3_Check_Your_Result.py")
        except Exception:
            st.info("Select **Check Your Result** from the left menu.")
    render_footer()
    st.stop()

if st.session_state.pop("just_analyzed", False):
    st.success("Your analysis is ready and saved privately to **My Prediction History**.")

is_malignant = result["predicted_class"] == 1
card_cls = "result-malignant" if is_malignant else "result-benign"
heading_cls = "result-heading-malignant" if is_malignant else "result-heading-benign"

if is_malignant:
    plain_meaning = (
        "The measurements you entered look more similar to **Malignant (cancerous)** patterns "
        "in past research records. **Please do not panic** — this is only a software estimate, "
        "not a confirmed diagnosis. Please book an appointment with a qualified doctor to review "
        "your official medical report."
    )
else:
    plain_meaning = (
        "The measurements you entered look more similar to **Benign (non-cancerous)** patterns "
        "in past research records. This is encouraging, **but it is not a medical guarantee**. "
        "Always confirm your results and follow-up plan with your doctor."
    )

st.markdown(
    f"""
    <div class="{card_cls}">
        <div class="result-badge">Experimental Estimate · Reference ID: {record.get('id', '—')}</div>
        <div class="{heading_cls}">{result['predicted_label']}</div>
        <div style="color:#334155; font-size:0.97rem; line-height:1.55;">
            {"Patterns appear closer to Malignant (cancerous) cases." if is_malignant else "Patterns appear closer to Benign (non-cancerous) cases."}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Out-of-range gentle reminders if any
if result.get("warnings"):
    with st.expander(f"Please double-check {len(result['warnings'])} unusual measurement(s)", expanded=False):
        for warn in result["warnings"]:
            st.warning(warn)

# Actual model-generated probabilities
c1, c2 = st.columns(2)
with c1:
    render_kpi_card(
        "Benign (Non-cancerous) Estimate",
        f"{result['benign_probability'] * 100:.1f}%",
        "Calculated directly by the trained tool",
        accent=COLORS["benign"],
    )
with c2:
    render_kpi_card(
        "Malignant (Cancerous) Estimate",
        f"{result['malignant_probability'] * 100:.1f}%",
        "Calculated directly by the trained tool",
        accent=COLORS["malignant"],
    )

st.plotly_chart(
    plotly_probability_bar(result["benign_probability"], result["malignant_probability"]),
    width="stretch",
)

# Plain-English meaning & important limitations
st.markdown('<div class="section-heading">What Does This Result Mean?</div>', unsafe_allow_html=True)
st.markdown(f'<div class="care-card"><p class="care-card-text">{plain_meaning}</p></div>', unsafe_allow_html=True)

st.markdown('<div class="section-heading">Important Limitations to Keep in Mind</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="notice-box">
        <ul style="margin:0.2rem 0 0 1.2rem; line-height:1.65;">
            <li><strong>Not a confirmed diagnosis:</strong> A computer estimate cannot replace a pathologist, mammogram, or doctor's exam.</li>
            <li><strong>Estimates are not certainty:</strong> Even a high percentage is only a statistical pattern match, never 100% proof.</li>
            <li><strong>Depends on accurate inputs:</strong> Any typo in a measurement can change the result.</li>
            <li><strong>Educational purpose only:</strong> This tool has not been clinically approved for hospital decisions.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

# Action buttons
st.markdown('<div class="section-heading">Next Steps</div>', unsafe_allow_html=True)
a1, a2, a3 = st.columns(3)
with a1:
    if pdf_bytes:
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=f"breast_health_report_{record.get('id', 'result')}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
with a2:
    if st.button("See Why This Result?", width="stretch"):
        try:
            st.switch_page("pages/5_Why_This_Result.py")
        except Exception:
            st.info("Select **Why This Result?** from the left menu.")
with a3:
    if st.button("Return to Form", width="stretch"):
        try:
            st.switch_page("pages/3_Check_Your_Result.py")
        except Exception:
            st.info("Select **Check Your Result** from the left menu.")

render_disclaimer()
render_footer()
