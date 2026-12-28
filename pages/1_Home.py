"""Page 1: Premium, modern, easy-to-understand Healthcare Home Page."""

from __future__ import annotations

import streamlit as st

from config import HERO_IMAGE_PATH
from utils.ui import (
    get_current_user,
    render_footer,
    render_top_header,
)

# Clean top navigation header with logo, links, and Login/Logout
render_top_header()

user = get_current_user()
if user is not None:
    demo_note = " (Demo Account)" if user.get("is_demo") else ""
    st.success(f"Welcome, **{user['name']}**{demo_note}! Your prediction history is private to your account.")

# Hero Section
hero_left, hero_right = st.columns([1.18, 1], vertical_alignment="center", gap="large")
with hero_left:
    st.markdown(
        """
        <div class="care-hero">
            <div class="care-pill">Educational Healthcare Tool</div>
            <h1>Understand Your Breast Health with AI-Assisted Analysis</h1>
            <p>
                Explore an educational machine learning tool that analyzes numerical breast tissue
                measurements.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns([1.15, 1])
    with b1:
        if st.button("Start Analysis", type="primary", width="stretch", key="hero_start_btn"):
            target = "pages/3_Check_Your_Result.py" if user is not None else "pages/0_Login.py"
            try:
                st.switch_page(target)
            except Exception:
                st.info("Use the menu above to open **Check Your Result**.")
    with b2:
        if st.button("How It Works", width="stretch", key="hero_how_btn"):
            try:
                st.switch_page("pages/2_How_to_Use.py")
            except Exception:
                st.info("Use the menu above to open **How to Use**.")

with hero_right:
    if HERO_IMAGE_PATH.exists():
        st.image(str(HERO_IMAGE_PATH), width="stretch")

# How It Works Section (4 Simple Steps)
st.markdown('<div class="section-heading">How It Works</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Follow four simple steps to run an analysis and save your summary report.</div>',
    unsafe_allow_html=True,
)
s1, s2, s3, s4 = st.columns(4)
steps = [
    ("1", "Login to Your Account", "Sign in with your account—or use the sample Demo account—to keep your results private."),
    ("2", "Enter 30 Measurements", "Copy the required 30 numerical measurements directly from your laboratory report."),
    ("3", "Get AI Prediction", "Receive a clear Benign or Malignant estimate with straightforward percentages."),
    ("4", "Explain & Download", "See which measurements influenced the result most and download your PDF report."),
]
for col, (num, title, desc) in zip((s1, s2, s3, s4), steps):
    with col:
        st.markdown(
            f'<div class="care-card">'
            f'<div class="step-num">{num}</div>'
            f'<h4 class="care-card-title">{title}</h4>'
            f'<p class="care-card-text">{desc}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

# Features Section (5 requested features)
st.markdown('<div class="section-heading">Key Features</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Everything you need in one calm, easy-to-navigate space.</div>',
    unsafe_allow_html=True,
)
row_top = st.columns(3)
row_bot = st.columns([1, 1, 1])

features = [
    ("🩺", "AI-Based Prediction", "Analyzes 30 numerical tissue measurements from a lab report to provide an experimental estimate."),
    ("📋", "Easy-to-Understand Results", "Plain-English Benign or Malignant summaries paired with clear, readable percentage bars."),
    ("💡", "SHAP Explainability", "Highlights which specific measurements pushed the estimate higher or lower—no guesswork."),
    ("🗂️", "Prediction History", "Private, account-protected log so you can revisit only your own past checks anytime."),
    ("📄", "PDF Report Download", "Download a neat, printable summary report to bring along to your doctor's appointment."),
]
for col, (icon, title, text) in zip([*row_top, row_bot[0], row_bot[1]], features):
    with col:
        st.markdown(
            f'<div class="care-card">'
            f'<div class="care-card-icon">{icon}</div>'
            f'<h4 class="care-card-title">{title}</h4>'
            f'<p class="care-card-text">{text}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
with row_bot[2]:
    st.markdown(
        """
        <div class="care-card" style="background:linear-gradient(135deg,#0B1F3A 0%,#0D9488 100%); color:#FFFFFF; border:none;">
            <div class="care-card-icon" style="background:rgba(255,255,255,0.16); border-color:rgba(255,255,255,0.28);">🚀</div>
            <h4 class="care-card-title" style="color:#FFFFFF;">Ready to Begin?</h4>
            <p class="care-card-text" style="color:#E2E8F0;">
                Have your lab report ready? Sign in with your account or try the sample demo account to explore.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Important Information Section
st.markdown('<div class="section-heading">Important Information</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="info-strip">
        <div class="info-strip-title">Please Read Before Using This Tool</div>
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:1rem; color:#334155; font-size:0.91rem; line-height:1.58;">
            <div>
                <strong style="color:#0B1F3A;">Numerical Measurements Only</strong><br>
                This application analyzes 30 numerical measurements from a laboratory report — it does <strong>not</strong> accept or read uploaded images.
            </div>
            <div>
                <strong style="color:#0B1F3A;">Educational &amp; Research Project</strong><br>
                Built for learning and informational exploration only. It has not been clinically approved for hospital use.
            </div>
            <div>
                <strong style="color:#0B1F3A;">Not a Medical Diagnosis</strong><br>
                Results are never a substitute for professional medical diagnosis, treatment, or advice from a qualified doctor.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

render_footer()
