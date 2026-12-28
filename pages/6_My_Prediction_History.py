"""Page 6: Account-Protected Prediction History (strictly private per logged-in user)."""

from __future__ import annotations

import streamlit as st

from config import COLORS, MODEL_PATH
from src.history_manager import (
    clear_history,
    delete_history_record,
    get_history_summary,
    history_to_dataframe,
    load_history,
)
from src.report_generator import generate_prediction_pdf
from utils.ui import (
    cached_load_metrics,
    get_current_user,
    get_private_owner_id,
    render_disclaimer,
    render_footer,
    render_kpi_card,
    render_page_header,
)

render_page_header(
    "My Prediction History",
    "View, download, or manage only your own saved reports. Other users can never see your history.",
)

current_user = get_current_user()
owner_id = get_private_owner_id()

# Strict account gate: logged-out visitors can never view any stored history
if current_user is None or owner_id is None:
    st.markdown(
        """
        <div class="care-card" style="text-align:center; padding:2rem 1.6rem;">
            <div style="font-size:2rem; margin-bottom:0.5rem;">🔒</div>
            <h3 class="care-card-title" style="font-size:1.25rem;">Please Log In to View Your Private History</h3>
            <p class="care-card-text" style="max-width:520px; margin:0.35rem auto 0 auto;">
                To protect privacy, prediction history is strictly linked to your personal account.
                Log in with your account or use the clearly labeled <strong>Demo User</strong> account to explore.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns([1.2, 1, 1.2])
    with c2:
        if st.button("Log In / Register", type="primary", width="stretch"):
            try:
                st.switch_page("pages/0_Login.py")
            except Exception:
                st.info("Open **Login / Account** from the menu.")
    render_disclaimer()
    render_footer()
    st.stop()

demo_label = " · Demo Account" if current_user.get("is_demo") else ""
st.success(f"Showing private history for **{current_user['name']}**{demo_label} (`{current_user['email']}`).")

records = load_history(owner_id=owner_id)
summary = get_history_summary(records)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("My Saved Checks", f"{summary['total']}", "Visible only to you", accent=COLORS["navy"])
with k2:
    render_kpi_card("Benign Estimates", f"{summary['benign']}", "Non-cancerous pattern", accent=COLORS["benign"])
with k3:
    render_kpi_card("Malignant Estimates", f"{summary['malignant']}", "Cancerous pattern", accent=COLORS["malignant"])
with k4:
    render_kpi_card("Most Recent", summary["latest_timestamp"], "Latest saved check", accent=COLORS["primary"])

if not records:
    st.info(
        "You have no saved predictions yet. Open **Check Your Result** to enter a lab report "
        "and your private record will appear here automatically."
    )
    if st.button("Start Analysis", type="primary"):
        try:
            st.switch_page("pages/3_Check_Your_Result.py")
        except Exception:
            st.info("Open **Check Your Result** from the menu.")
    render_disclaimer()
    render_footer()
    st.stop()

st.markdown('<div class="section-heading">Your Past Reports</div>', unsafe_allow_html=True)
df_hist = history_to_dataframe(records)
st.dataframe(df_hist, width="stretch", hide_index=True)

st.markdown('<div class="section-heading">View or Download a Report</div>', unsafe_allow_html=True)
label_map = {
    r["id"]: f"{r['timestamp']} — {r['predicted_label']} (Report ID: {r['id']})"
    for r in records
}
sel_id = st.selectbox(
    "Choose one of your saved reports:",
    options=list(label_map.keys()),
    format_func=lambda k: label_map[k],
)
sel_rec = next(r for r in records if r["id"] == sel_id)

metrics = None
if MODEL_PATH.exists():
    try:
        metrics = cached_load_metrics()
    except FileNotFoundError:
        metrics = None

v1, v2 = st.columns([1.45, 1])
with v1:
    is_mal = int(sel_rec["predicted_class"]) == 1
    card_cls = "result-malignant" if is_mal else "result-benign"
    st.markdown(
        f'<div class="{card_cls}" style="padding:1.1rem 1.3rem;">'
        f'<div class="result-badge">Report ID: {sel_rec["id"]} · {sel_rec["timestamp"]}</div>'
        f'<div style="font-size:1.35rem; font-weight:800; color:#0B1F3A; margin:0.2rem 0;">{sel_rec["predicted_label"]}</div>'
        f'<div style="font-size:0.9rem; color:#334155;">'
        f'Benign: <strong>{float(sel_rec["benign_probability"])*100:.1f}%</strong> &nbsp;|&nbsp; '
        f'Malignant: <strong>{float(sel_rec["malignant_probability"])*100:.1f}%</strong>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
    if sel_rec.get("explanation_text"):
        st.write(sel_rec["explanation_text"])

with v2:
    pdf_bytes = generate_prediction_pdf(sel_rec, metrics=metrics)
    st.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name=f"breast_health_report_{sel_rec['id']}.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )
    if st.button("Delete This Report", width="stretch"):
        delete_history_record(sel_rec["id"], owner_id=owner_id)
        st.success("Report deleted from your private history.")
        st.rerun()

with st.expander("Clear All My Saved History", expanded=False):
    st.warning("This permanently deletes only **your** saved reports.")
    confirm = st.checkbox("Yes, delete all of my saved reports.")
    if st.button("Clear My History", disabled=not confirm):
        clear_history(owner_id=owner_id)
        st.success("Your private history has been cleared.")
        st.rerun()

render_disclaimer()
render_footer()
