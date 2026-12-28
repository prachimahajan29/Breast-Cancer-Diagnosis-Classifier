"""Main entry point for the Breast Cancer Diagnosis Classifier Streamlit app.

Supports one-click launch via both:
  1. `streamlit run app.py`
  2. Clicking the Run button directly on `app.py` (`python app.py`)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the repository root is always on sys.path (fixes ModuleNotFoundError
# for `src`, `utils`, and `config` across local runs and Streamlit Community Cloud).
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.runtime.scriptrunner import get_script_run_ctx


def _launched_directly() -> bool:
    """Return True when executed via `python app.py` instead of `streamlit run`."""
    return __name__ == "__main__" and get_script_run_ctx() is None


if _launched_directly():
    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        str(Path(__file__).resolve()),
        "--server.port=8501",
        "--server.headless=false",
    ]
    raise SystemExit(stcli.main())

import streamlit as st

from src.auth import ensure_demo_user
from utils.ui import (
    inject_custom_css,
    render_sidebar_branding,
    render_sidebar_footer,
)

st.set_page_config(
    page_title="Breast Health Check — Breast Cancer Diagnosis Classifier",
    page_icon=":material/favorite:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ensure_demo_user()
inject_custom_css()

with st.sidebar:
    render_sidebar_branding()

home_page = st.Page("pages/1_Home.py", title="Home", icon=":material/home:", default=True)
how_to_page = st.Page("pages/2_How_to_Use.py", title="How to Use", icon=":material/menu_book:")
check_page = st.Page("pages/3_Check_Your_Result.py", title="Check Your Result", icon=":material/edit_note:")
result_page = st.Page("pages/4_Prediction_Result.py", title="Prediction Result", icon=":material/assignment_turned_in:")
why_page = st.Page("pages/5_Why_This_Result.py", title="Why This Result?", icon=":material/lightbulb:")
history_page = st.Page("pages/6_My_Prediction_History.py", title="My History", icon=":material/history:")
faq_page = st.Page("pages/7_Help_and_FAQ.py", title="Help & FAQ", icon=":material/help:")
about_page = st.Page("pages/8_About.py", title="About", icon=":material/info:")
login_page = st.Page("pages/0_Login.py", title="Login / Account", icon=":material/login:")

nav_groups = {
    "Menu": [
        home_page,
        how_to_page,
        check_page,
        result_page,
        why_page,
        history_page,
        faq_page,
        about_page,
        login_page,
    ]
}

with st.sidebar:
    show_dev = st.toggle(
        "Developer / Admin Tools",
        value=False,
        help="Optional technical pages for researchers and developers.",
    )

if show_dev:
    nav_groups["Admin / Developer"] = [
        st.Page("pages/dev_1_Dataset_Explorer.py", title="Dataset Explorer", icon=":material/table_chart:"),
        st.Page("pages/dev_2_Data_Visualization.py", title="Data Visualization", icon=":material/bar_chart:"),
        st.Page("pages/dev_3_Model_Performance.py", title="Model Performance", icon=":material/analytics:"),
    ]

nav = st.navigation(nav_groups)
render_sidebar_footer()
nav.run()
