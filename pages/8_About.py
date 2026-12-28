"""Page 8: Short, clear About page for ordinary users (no technical clutter)."""

from __future__ import annotations

import streamlit as st

from utils.ui import render_footer, render_page_header

render_page_header(
    "About",
    "Learn briefly what this tool is for, what it cannot do, and how to use it responsibly.",
)

st.markdown(
    """
    <div class="care-card">
        <h3 class="care-card-title">What Is Breast Cancer Diagnosis Classifier?</h3>
        <p class="care-card-text">
            This is a simple, private web tool created for educational and research purposes.
            It helps users read and explore the 30 numerical cell measurements from a breast biopsy
            laboratory report by providing a clear estimate (<strong>Benign</strong> or
            <strong>Malignant</strong>), a plain-language explanation of the biggest factors behind
            that estimate, and a clean PDF summary.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="care-card">
            <h3 class="care-card-title">Purpose</h3>
            <ul style="color:#475569; font-size:0.93rem; line-height:1.7; margin:0.2rem 0 0 1.15rem;">
                <li>Offer a calm, easy-to-read educational experience for non-technical users.</li>
                <li>Turn complex cell measurements into understandable visual summaries.</li>
                <li>Support transparent learning by explaining which factors shaped each estimate.</li>
                <li>Help users prepare a neat printable summary to bring to a medical appointment.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        """
        <div class="care-card">
            <h3 class="care-card-title">Important Limitations</h3>
            <ul style="color:#475569; font-size:0.93rem; line-height:1.7; margin:0.2rem 0 0 1.15rem;">
                <li>Trained on a limited historical research dataset rather than live hospital systems.</li>
                <li>Cannot review X-rays, ultrasounds, mammograms, or personal medical history.</li>
                <li>Errors in typed measurements can change the estimated result.</li>
                <li>Never guarantees accuracy for any individual person.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="notice-box" style="margin-top:0.5rem;">
        <h4 style="margin:0 0 0.35rem 0; color:#78350F;">Medical Disclaimer</h4>
        <p style="margin:0; line-height:1.6;">
            This application is developed for educational and research purposes only. It is
            <strong>not</strong> a certified medical diagnostic device and must never be used as a
            substitute for professional medical advice, diagnosis, laboratory review, or treatment.
            Always consult a qualified doctor regarding any health questions or test results.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "Note for researchers & developers: Optional technical tools (Dataset Explorer, Data Visualization, "
    "and Model Performance) can be enabled from the toggle at the bottom of the left menu."
)

render_footer()
