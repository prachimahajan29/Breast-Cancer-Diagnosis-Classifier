"""Login & Registration page with clearly labeled Demo User account."""

from __future__ import annotations

import streamlit as st

from config import DEMO_USER_EMAIL, DEMO_USER_NAME
from src.auth import authenticate_user, ensure_demo_user, register_user
from utils.ui import (
    get_current_user,
    login_user_session,
    logout_user_session,
    render_disclaimer,
    render_footer,
    render_page_header,
)

# Guarantee the Demo User exists (stored with salted hash, never plain text)
ensure_demo_user()

render_page_header(
    "Account Access",
    "Log in or create a free account to save and access your private prediction history securely.",
)

current_user = get_current_user()
if current_user is not None:
    demo_badge = " (Demo Account)" if current_user.get("is_demo") else ""
    st.success(f"You are currently signed in as **{current_user['name']}**{demo_badge} (`{current_user['email']}`).")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Start Analysis", type="primary", width="stretch"):
            try:
                st.switch_page("pages/3_Check_Your_Result.py")
            except Exception:
                st.info("Select **Check Your Result** from the menu.")
    with c2:
        if st.button("My Prediction History", width="stretch"):
            try:
                st.switch_page("pages/6_My_Prediction_History.py")
            except Exception:
                st.info("Select **My History** from the menu.")
    with c3:
        if st.button("Logout", width="stretch"):
            logout_user_session()
            st.success("You have been logged out safely.")
            st.rerun()
    render_disclaimer()
    render_footer()
    st.stop()

# Clearly labeled Sample / Demo Account Box
st.markdown(
    f"""
    <div class="demo-box">
        <strong>Sample Demo Account (For Testing)</strong><br>
        Use this demo account to explore the website immediately without registering:<br>
        <strong>Name:</strong> {DEMO_USER_NAME} &nbsp;|&nbsp;
        <strong>Email:</strong> <code>{DEMO_USER_EMAIL}</code> &nbsp;|&nbsp;
        <strong>Password:</strong> <code>Demo@123</code><br>
        <span style="font-size:0.82rem; color:#0369A1;">
            Note: This is a clearly labeled sample account. All passwords are stored securely as salted hashes, never in plain text.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Clean Login & Registration tabs
col_main, col_side = st.columns([1.4, 1], gap="large")
with col_main:
    tab_login, tab_register = st.tabs(["Log In", "Create New Account"])

    with tab_login:
        with st.form("login_form"):
            email_in = st.text_input(
                "Email Address",
                value=st.session_state.get("demo_prefill_email", ""),
                placeholder="Enter your email address",
            )
            pass_in = st.text_input(
                "Password",
                value=st.session_state.get("demo_prefill_pw", ""),
                type="password",
                placeholder="Enter your password",
            )
            login_submit = st.form_submit_button("Log In", type="primary", width="stretch")

        if login_submit:
            ok, msg, user = authenticate_user(email_in, pass_in)
            if ok and user is not None:
                st.session_state.pop("demo_prefill_email", None)
                st.session_state.pop("demo_prefill_pw", None)
                login_user_session(user)
                st.success(msg)
                try:
                    st.switch_page("pages/1_Home.py")
                except Exception:
                    st.rerun()
            else:
                st.error(msg)

        if st.button("Fill Sample Demo Credentials", width="stretch"):
            st.session_state["demo_prefill_email"] = DEMO_USER_EMAIL
            st.session_state["demo_prefill_pw"] = "Demo@123"
            st.rerun()

    with tab_register:
        with st.form("register_form"):
            reg_name = st.text_input("Full Name", placeholder="e.g., Priya Sharma")
            reg_email = st.text_input("Email Address", placeholder="you@example.com")
            reg_pw = st.text_input("Create Password (min. 6 characters)", type="password")
            reg_pw2 = st.text_input("Confirm Password", type="password")
            reg_submit = st.form_submit_button("Create Account", type="primary", width="stretch")

        if reg_submit:
            ok, msg, user = register_user(reg_name, reg_email, reg_pw, reg_pw2)
            if ok and user is not None:
                login_user_session(user)
                st.success(msg)
                try:
                    st.switch_page("pages/1_Home.py")
                except Exception:
                    st.rerun()
            else:
                st.error(msg)

with col_side:
    st.markdown(
        """
        <div class="care-card">
            <div class="care-card-icon">🔒</div>
            <h4 class="care-card-title">Why Create an Account?</h4>
            <ul style="color:#475569; font-size:0.9rem; line-height:1.7; margin:0.2rem 0 0 1.1rem;">
                <li>Keep your prediction history <strong>strictly private</strong> to your own account.</li>
                <li>Return anytime to view or download past PDF reports.</li>
                <li>Other users can <strong>never</strong> view or delete your saved records.</li>
                <li>Passwords are protected using salted PBKDF2-SHA256 hashing.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_disclaimer()
render_footer()
