"""Page 7: Help & FAQ written in calm, everyday English."""

from __future__ import annotations

import streamlit as st

from utils.ui import render_disclaimer, render_footer, render_page_header

render_page_header(
    "Help & Frequently Asked Questions",
    "Simple answers to the most common questions about this tool and your results.",
)

faqs = [
    (
        "What is this application?",
        "This is an educational health-support tool that reviews 30 numerical measurements from a "
        "breast cell laboratory report and estimates whether those patterns look closer to Benign "
        "(non-cancerous) or Malignant (cancerous) cases seen in past research data. It also explains "
        "which measurements influenced the estimate most.",
    ),
    (
        "What is Benign?",
        "**Benign** means **non-cancerous**. Benign lumps or cell changes do not spread to other "
        "parts of the body. Even when a result looks Benign, you should still confirm it with your doctor.",
    ),
    (
        "What is Malignant?",
        "**Malignant** means **cancerous**. Malignant cells can grow irregularly and may spread if "
        "not treated. Remember: a Malignant estimate from this app is **not** a confirmed diagnosis—only "
        "a qualified doctor and official pathology review can confirm that.",
    ),
    (
        "What information is required?",
        "You need all **30 numerical cell measurements** from a fine-needle biopsy laboratory report "
        "(grouped into Average Cell Measurements, Variation Between Cells, and Largest or Most Irregular Cells). "
        "If you do not have these numbers, please ask your clinic—do not guess values.",
    ),
    (
        "How do I understand the result?",
        "Look at two things together: the **estimated label** (Benign or Malignant) and the **percentages** "
        "shown beneath it. Then open **Why This Result?** to see which specific measurements pushed the "
        "estimate closer to Benign (green) or closer to Malignant (red).",
    ),
    (
        "Is this a medical diagnosis?",
        "**No.** This tool is strictly for education and informational support. It is not a certified "
        "medical device and has not been approved by health regulators for diagnosing patients.",
    ),
    (
        "What should I do after receiving a result?",
        "Download the **PDF Report** using the button on the result page and **speak with a qualified "
        "doctor, breast specialist, or healthcare provider**. They will review your official pathology "
        "report, imaging, and medical history together to give you accurate guidance.",
    ),
    (
        "Is my information private?",
        "Yes. We do **not** ask for your name, email, phone number, or ID. Your saved history is "
        "isolated to your own private session (or your optional personal passcode) so no other user "
        "can see your records.",
    ),
]

for idx, (question, answer) in enumerate(faqs):
    with st.expander(question, expanded=(idx < 2)):
        st.markdown(answer)

st.write("")
st.markdown(
    """
    <div class="care-card">
        <h4 class="care-card-title">Need a Step-by-Step Walkthrough?</h4>
        <p class="care-card-text">
            Visit <strong>How to Use</strong> in the left menu for a clear 6-step guide and simple
            meanings for all 30 measurements.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

render_disclaimer()
render_footer()
