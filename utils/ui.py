"""Modern white, navy blue & teal healthcare UI components, auth session helpers, header & footer."""

from __future__ import annotations

import streamlit as st

from config import COLORS, DISCLAIMER_TEXT, MODEL_PATH, SHAP_ARTIFACTS_PATH
from src.auth import ensure_demo_user
from src.data_loader import load_dataset
from src.evaluate_model import load_classification_report, load_evaluation_metrics
from src.prediction import load_model
from src.shap_explainer import load_shap_artifacts
from utils.validation import load_feature_stats

# Crisp inline SVG healthcare logo (navy shield/heart silhouette with teal pulse line)
LOGO_SVG = """
<svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Logo">
  <rect width="36" height="36" rx="10" fill="url(#bccGrad)"/>
  <path d="M18 27.5C18 27.5 9.5 22.1 9.5 15.2C9.5 12.1 11.9 9.8 14.8 9.8C16.4 9.8 17.5 10.6 18 11.5C18.5 10.6 19.6 9.8 21.2 9.8C24.1 9.8 26.5 12.1 26.5 15.2C26.5 22.1 18 27.5 18 27.5Z" stroke="#FFFFFF" stroke-width="1.9" fill="rgba(255,255,255,0.12)"/>
  <path d="M11.8 16.8H14.8L16.3 13.7L18.4 20.1L20.1 16.8H24.2" stroke="#5EEAD4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
  <defs>
    <linearGradient id="bccGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
      <stop stop-color="#0B1F3A"/>
      <stop offset="1" stop-color="#0D9488"/>
    </linearGradient>
  </defs>
</svg>
"""


def get_current_user() -> dict | None:
    """Return the authenticated user dictionary, or None if logged out."""
    ensure_demo_user()
    return st.session_state.get("current_user")


def is_logged_in() -> bool:
    return get_current_user() is not None


def login_user_session(user: dict) -> None:
    """Store authenticated user in session and clear any stale previous user result."""
    st.session_state.pop("latest_result", None)
    st.session_state.pop("latest_record", None)
    st.session_state.pop("latest_pdf_bytes", None)
    st.session_state["current_user"] = {
        "name": str(user["name"]),
        "email": str(user["email"]).lower(),
        "is_demo": bool(user.get("is_demo", False)),
        "created_at": str(user.get("created_at", "")),
    }


def logout_user_session() -> None:
    """Log out cleanly and clear all user-specific results from session memory."""
    for key in (
        "current_user",
        "latest_result",
        "latest_record",
        "latest_pdf_bytes",
        "just_analyzed",
        "custom_passcode",
    ):
        st.session_state.pop(key, None)


def get_private_owner_id() -> str | None:
    """Return strict per-user owner key when logged in, otherwise None."""
    user = get_current_user()
    if user is None:
        return None
    return f"user:{user['email'].lower()}"


def inject_custom_css() -> None:
    """Apply premium white, navy blue & teal healthcare dashboard CSS."""
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
                color: {COLORS['navy']};
            }}

            .stApp {{
                background-color: #FFFFFF;
            }}

            .block-container {{
                padding-top: 0.9rem;
                padding-bottom: 1.8rem;
                max-width: 1180px;
            }}

            /* Gentle entrance animation */
            @keyframes fadeUpSoft {{
                from {{ opacity: 0; transform: translateY(8px); }}
                to {{ opacity: 1; transform: translateY(0); }}
            }}

            /* Top Navigation Header Bar */
            .top-nav-shell {{
                background: #FFFFFF;
                border-bottom: 1px solid #E2E8F0;
                padding: 0.55rem 0 0.6rem 0;
                margin-bottom: 1.1rem;
            }}
            .brand-lockup {{
                display: flex;
                align-items: center;
                gap: 0.6rem;
                text-decoration: none;
            }}
            .brand-title {{
                color: {COLORS['navy']};
                font-size: 0.98rem;
                font-weight: 800;
                line-height: 1.15;
                letter-spacing: -0.015em;
            }}
            .brand-sub {{
                color: {COLORS['primary']};
                font-size: 0.7rem;
                font-weight: 600;
                letter-spacing: 0.02em;
            }}
            .user-chip {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                background: #F0FDFA;
                border: 1px solid #99F6E4;
                color: {COLORS['navy']};
                font-size: 0.78rem;
                font-weight: 700;
                padding: 0.32rem 0.65rem;
                border-radius: 999px;
                white-space: nowrap;
            }}
            .demo-tag {{
                background: #0B1F3A;
                color: #FFFFFF;
                font-size: 0.62rem;
                font-weight: 700;
                padding: 0.1rem 0.38rem;
                border-radius: 999px;
                letter-spacing: 0.04em;
                text-transform: uppercase;
            }}

            /* Hero Section */
            .care-hero {{
                background: linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 52%, #EFF6FF 100%);
                border: 1px solid #E2E8F0;
                border-radius: 22px;
                padding: 2.2rem 2.3rem;
                box-shadow: 0 10px 30px rgba(11, 31, 58, 0.05);
                animation: fadeUpSoft 0.4s ease-out;
                margin-bottom: 1rem;
            }}
            .care-pill {{
                display: inline-block;
                background: #CCFBF1;
                color: #0F766E;
                font-size: 0.76rem;
                font-weight: 700;
                padding: 0.3rem 0.85rem;
                border-radius: 999px;
                margin-bottom: 0.9rem;
                letter-spacing: 0.03em;
                text-transform: uppercase;
            }}
            .care-hero h1 {{
                color: {COLORS['navy']} !important;
                font-size: 2.25rem;
                font-weight: 800;
                line-height: 1.16;
                margin: 0 0 0.7rem 0;
                letter-spacing: -0.028em;
            }}
            .care-hero p {{
                color: #334155;
                font-size: 1.04rem;
                line-height: 1.62;
                margin: 0;
            }}

            /* Clean Page Header */
            .page-header {{
                border-left: 5px solid {COLORS['primary']};
                padding: 0.35rem 0 0.35rem 1.05rem;
                margin-bottom: 1.2rem;
                animation: fadeUpSoft 0.35s ease-out;
            }}
            .page-header h1 {{
                color: {COLORS['navy']} !important;
                font-size: 1.75rem;
                font-weight: 800;
                margin: 0 0 0.25rem 0;
                letter-spacing: -0.02em;
            }}
            .page-header p {{
                color: {COLORS['slate']};
                font-size: 0.97rem;
                margin: 0;
                line-height: 1.55;
            }}

            /* Elevated Healthcare Cards */
            .care-card, .pro-card {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 16px;
                padding: 1.3rem 1.4rem;
                box-shadow: 0 3px 12px rgba(11, 31, 58, 0.04);
                height: 100%;
                margin-bottom: 0.9rem;
                transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
                animation: fadeUpSoft 0.42s ease-out;
            }}
            .care-card:hover, .pro-card:hover {{
                transform: translateY(-3px);
                box-shadow: 0 10px 24px rgba(11, 31, 58, 0.09);
                border-color: #99F6E4;
            }}
            .care-card-icon {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 40px;
                height: 40px;
                border-radius: 12px;
                background: #F0FDFA;
                border: 1px solid #CCFBF1;
                font-size: 1.15rem;
                margin-bottom: 0.65rem;
            }}
            .card-pill {{
                display: inline-block;
                background: #EFF6FF;
                color: #0284C7;
                font-size: 0.7rem;
                font-weight: 700;
                padding: 0.18rem 0.6rem;
                border-radius: 999px;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.5rem;
            }}
            .care-card-title, .pro-card-title {{
                color: {COLORS['navy']};
                font-size: 1.03rem;
                font-weight: 700;
                margin: 0 0 0.4rem 0;
            }}
            .care-card-text, .pro-card-text {{
                color: #475569;
                font-size: 0.91rem;
                line-height: 1.58;
                margin: 0;
            }}

            /* Step Number Badge */
            .step-num {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 36px;
                height: 36px;
                border-radius: 999px;
                background: linear-gradient(135deg, #0B1F3A 0%, #0D9488 100%);
                color: #FFFFFF;
                font-weight: 800;
                font-size: 0.95rem;
                margin-bottom: 0.65rem;
            }}

            /* Important Info Panel */
            .info-strip {{
                background: #F8FAFC;
                border: 1px solid #DCE6F1;
                border-left: 5px solid {COLORS['navy']};
                border-radius: 16px;
                padding: 1.25rem 1.5rem;
                margin-top: 0.5rem;
                margin-bottom: 1rem;
            }}
            .info-strip-title {{
                color: {COLORS['navy']};
                font-size: 1.04rem;
                font-weight: 800;
                margin: 0 0 0.55rem 0;
            }}

            /* Result Cards */
            .result-benign {{
                background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%);
                border: 1px solid #A7F3D0;
                border-left: 6px solid {COLORS['benign']};
                border-radius: 18px;
                padding: 1.6rem 1.8rem;
                margin-bottom: 1.15rem;
                box-shadow: 0 6px 20px rgba(5, 150, 105, 0.09);
            }}
            .result-malignant {{
                background: linear-gradient(135deg, #FEF2F2 0%, #FFFFFF 100%);
                border: 1px solid #FECACA;
                border-left: 6px solid {COLORS['malignant']};
                border-radius: 18px;
                padding: 1.6rem 1.8rem;
                margin-bottom: 1.15rem;
                box-shadow: 0 6px 20px rgba(220, 38, 38, 0.09);
            }}
            .result-badge {{
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #475569;
            }}
            .result-heading-benign {{
                color: #065F46;
                font-size: 2rem;
                font-weight: 800;
                margin: 0.25rem 0 0.45rem 0;
            }}
            .result-heading-malignant {{
                color: #991B1B;
                font-size: 2rem;
                font-weight: 800;
                margin: 0.25rem 0 0.45rem 0;
            }}

            /* Demo Credentials Box */
            .demo-box {{
                background: #F0F9FF;
                border: 1px solid #BAE6FD;
                border-left: 4px solid #0284C7;
                border-radius: 14px;
                padding: 1.05rem 1.25rem;
                margin-bottom: 1rem;
                color: #0C4A6E;
                font-size: 0.9rem;
                line-height: 1.6;
            }}

            /* KPI Cards */
            .kpi-card {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 4px solid {COLORS['primary']};
                border-radius: 14px;
                padding: 1.05rem 1.2rem;
                box-shadow: 0 3px 10px rgba(11, 31, 58, 0.04);
                height: 100%;
            }}
            .kpi-label {{
                color: #64748B;
                font-size: 0.74rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.35rem;
            }}
            .kpi-value {{
                color: {COLORS['navy']};
                font-size: 1.65rem;
                font-weight: 800;
                line-height: 1.15;
            }}
            .kpi-sub {{
                color: #64748B;
                font-size: 0.79rem;
                margin-top: 0.25rem;
            }}

            .section-heading {{
                color: {COLORS['navy']};
                font-size: 1.32rem;
                font-weight: 800;
                margin: 1.65rem 0 0.85rem 0;
                letter-spacing: -0.015em;
            }}
            .section-sub {{
                color: #64748B;
                font-size: 0.94rem;
                margin: -0.55rem 0 1rem 0;
            }}

            /* Notice & Observation boxes */
            .notice-box {{
                background: #FFFBEB;
                border: 1px solid #FDE68A;
                border-left: 4px solid {COLORS['warning']};
                color: #78350F;
                padding: 0.85rem 1.1rem;
                border-radius: 12px;
                font-size: 0.89rem;
                line-height: 1.52;
                margin-bottom: 1rem;
            }}
            .obs-box {{
                background: #F0F9FF;
                border: 1px solid #BAE6FD;
                border-left: 4px solid {COLORS['sky']};
                color: #0C4A6E;
                padding: 0.8rem 1.05rem;
                border-radius: 10px;
                font-size: 0.89rem;
                line-height: 1.52;
                margin-top: 0.5rem;
                margin-bottom: 0.9rem;
            }}

            /* Light Healthcare Sidebar */
            section[data-testid="stSidebar"] {{
                background-color: #F8FAFC;
                border-right: 1px solid #E2E8F0;
            }}
            section[data-testid="stSidebar"] a[aria-current="page"] {{
                background-color: #CCFBF1 !important;
                border-left: 3px solid {COLORS['primary']} !important;
                border-radius: 8px;
                font-weight: 700;
            }}
            section[data-testid="stSidebar"] a:hover {{
                background-color: #E2E8F0 !important;
                border-radius: 8px;
            }}
            .sidebar-brand {{
                display: flex;
                align-items: center;
                gap: 0.55rem;
                padding: 0.2rem 0 0.75rem 0;
                border-bottom: 1px solid #E2E8F0;
                margin-bottom: 0.55rem;
            }}
            .sidebar-note {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 0.7rem 0.85rem;
                font-size: 0.79rem;
                color: #475569;
                line-height: 1.45;
            }}

            /* Primary Teal Buttons */
            div.stButton > button[kind="primary"],
            div.stFormSubmitButton > button[kind="primary"] {{
                background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%);
                color: #FFFFFF;
                border: none;
                border-radius: 10px;
                font-weight: 700;
                padding: 0.58rem 1.2rem;
                font-size: 0.95rem;
                box-shadow: 0 4px 14px rgba(13, 148, 136, 0.24);
                transition: transform 0.14s ease, box-shadow 0.14s ease;
            }}
            div.stButton > button[kind="primary"]:hover,
            div.stFormSubmitButton > button[kind="primary"]:hover {{
                background: linear-gradient(135deg, #0F766E 0%, #0B1F3A 100%);
                transform: translateY(-1px);
            }}

            /* Footer */
            .app-footer {{
                margin-top: 2.6rem;
                padding: 1.4rem 1.6rem 1.2rem 1.6rem;
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-top: 3px solid {COLORS['navy']};
                border-radius: 16px;
            }}
            .footer-grid-title {{
                color: {COLORS['navy']};
                font-size: 0.85rem;
                font-weight: 800;
                margin-bottom: 0.3rem;
            }}
            .footer-grid-text {{
                color: #64748B;
                font-size: 0.8rem;
                line-height: 1.5;
                margin: 0;
            }}

            /* Responsive Tablet & Mobile */
            @media (max-width: 768px) {{
                .block-container {{
                    padding-left: 0.9rem;
                    padding-right: 0.9rem;
                }}
                .care-hero {{
                    padding: 1.35rem 1.15rem;
                }}
                .care-hero h1 {{
                    font-size: 1.65rem;
                }}
                .result-heading-benign,
                .result-heading-malignant {{
                    font-size: 1.5rem;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_header() -> None:
    """Render clean, responsive top header with logo, nav links & Login/Logout."""
    user = get_current_user()

    st.markdown('<div class="top-nav-shell">', unsafe_allow_html=True)
    cols = st.columns([2.25, 0.85, 1.05, 1.35, 1.0, 0.72, 1.95], vertical_alignment="center")
    with cols[0]:
        st.markdown(
            f'<div class="brand-lockup">{LOGO_SVG}'
            '<div><div class="brand-title">Breast Health Check</div>'
            '<div class="brand-sub">Breast Cancer Diagnosis Classifier</div></div></div>',
            unsafe_allow_html=True,
        )
    nav_items = [
        (cols[1], "pages/1_Home.py", "Home"),
        (cols[2], "pages/2_How_to_Use.py", "How to Use"),
        (cols[3], "pages/3_Check_Your_Result.py", "Check Your Result"),
        (cols[4], "pages/6_My_Prediction_History.py", "My History"),
        (cols[5], "pages/7_Help_and_FAQ.py", "Help"),
    ]
    for col, path, label in nav_items:
        with col:
            try:
                st.page_link(path, label=label, width="stretch")
            except Exception:
                st.caption(label)

    with cols[6]:
        if user is not None:
            u_c1, u_c2 = st.columns([1.45, 0.95], vertical_alignment="center")
            demo_pill = '<span class="demo-tag">Demo</span>' if user.get("is_demo") else ""
            with u_c1:
                st.markdown(
                    f'<div class="user-chip">{user["name"]} {demo_pill}</div>',
                    unsafe_allow_html=True,
                )
            with u_c2:
                if st.button("Logout", key="hdr_logout_btn", width="stretch"):
                    logout_user_session()
                    st.rerun()
        else:
            if st.button("Log In / Register", key="hdr_login_btn", type="primary", width="stretch"):
                try:
                    st.switch_page("pages/0_Login.py")
                except Exception:
                    st.info("Open **Login / Account** in the sidebar.")

    st.markdown("</div>", unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render top header bar and clean page heading."""
    render_top_header()
    st.markdown(
        f'<div class="page-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_page_banner(badge: str, title: str, subtitle: str) -> None:
    """Backward-compatible wrapper for optional Developer Tools pages."""
    render_page_header(title, subtitle)


def render_disclaimer() -> None:
    """Render a calm, clear medical disclaimer notice."""
    st.markdown(
        '<div class="notice-box">'
        "<strong>Important Notice:</strong> This is an educational and research tool only. "
        "It is <strong>not</strong> a certified medical diagnosis. Always review any lab report "
        "with a qualified healthcare professional."
        "</div>",
        unsafe_allow_html=True,
    )


def render_observation(text: str) -> None:
    """Render a gentle observation callout box (used in Developer Tools)."""
    st.markdown(f'<div class="obs-box"><strong>Note:</strong> {text}</div>', unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: str | None = None) -> None:
    """Render a clean KPI summary card."""
    border_style = f"border-top-color: {accent};" if accent else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="{border_style}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_branding() -> None:
    """Render logo branding and active account status inside the sidebar."""
    st.markdown(
        f'<div class="sidebar-brand">{LOGO_SVG}'
        '<div><div style="font-size:1.02rem; font-weight:800; color:#0B1F3A;">Breast Health Check</div>'
        '<div style="font-size:0.74rem; color:#0D9488; font-weight:600;">AI-Assisted Analysis</div></div></div>',
        unsafe_allow_html=True,
    )
    user = get_current_user()
    if user is not None:
        badge = " · Demo Account" if user.get("is_demo") else ""
        st.markdown(
            f"<div style='font-size:0.82rem; color:#0B1F3A; background:#F0FDFA; border:1px solid #99F6E4; "
            f"border-radius:10px; padding:0.55rem 0.7rem; margin-bottom:0.55rem;'>"
            f"Signed in as<br><strong>{user['name']}</strong>{badge}</div>",
            unsafe_allow_html=True,
        )
        if st.button("Logout", key="sb_logout_btn", width="stretch"):
            logout_user_session()
            st.rerun()


def render_sidebar_footer() -> None:
    """Render calm privacy & disclaimer card inside sidebar."""
    with st.sidebar:
        st.divider()
        st.markdown(
            '<div class="sidebar-note">'
            "<strong style='color:#0B1F3A;'>Private &amp; Educational</strong><br>"
            "Each user's prediction history stays strictly private. "
            "Never replaces professional medical care."
            "</div>",
            unsafe_allow_html=True,
        )


def render_footer() -> None:
    """Render professional footer with About, Help & FAQ, Privacy Info & Medical Disclaimer."""
    st.markdown('<div class="app-footer">', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        st.markdown('<div class="footer-grid-title">About Project</div>', unsafe_allow_html=True)
        try:
            st.page_link("pages/8_About.py", label="About Breast Health Check")
        except Exception:
            st.caption("About Breast Health Check")
        st.markdown(
            '<p class="footer-grid-text">Educational ML tool analyzing 30 numerical breast tissue measurements.</p>',
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown('<div class="footer-grid-title">Help &amp; FAQ</div>', unsafe_allow_html=True)
        try:
            st.page_link("pages/7_Help_and_FAQ.py", label="Common Questions")
        except Exception:
            st.caption("Common Questions")
        try:
            st.page_link("pages/2_How_to_Use.py", label="How to Use Guide")
        except Exception:
            st.caption("How to Use Guide")
    with f3:
        st.markdown('<div class="footer-grid-title">Privacy Information</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="footer-grid-text">Passwords are salted &amp; hashed (never plain text). '
            "Prediction history is isolated per user account.</p>",
            unsafe_allow_html=True,
        )
    with f4:
        st.markdown('<div class="footer-grid-title">Medical Disclaimer</div>', unsafe_allow_html=True)
        st.markdown(f'<p class="footer-grid-text">{DISCLAIMER_TEXT}</p>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def check_model_or_stop() -> bool:
    """Show a friendly message if the analysis engine is not ready yet."""
    if not MODEL_PATH.exists():
        st.error(
            "The analysis tool is not ready yet. Please ask the administrator to run "
            "`python -m src.train_model` once to prepare the prediction engine."
        )
        return False
    return True


@st.cache_data(show_spinner=False)
def cached_load_dataset():
    return load_dataset(save_snapshot=False)


@st.cache_resource(show_spinner=False)
def cached_load_model():
    return load_model()


@st.cache_data(show_spinner=False)
def cached_load_metrics():
    return load_evaluation_metrics()


@st.cache_data(show_spinner=False)
def cached_load_report():
    return load_classification_report()


@st.cache_resource(show_spinner=False)
def cached_load_shap_artifacts():
    return load_shap_artifacts()


@st.cache_data(show_spinner=False)
def cached_load_feature_stats():
    return load_feature_stats()
