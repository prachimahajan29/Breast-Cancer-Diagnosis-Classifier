"""Page 3: Check Your Result — Clean 30-input form protecting per-user history."""

from __future__ import annotations

import streamlit as st

from config import (
    FEATURE_NAMES,
    FRIENDLY_FEATURE_DESCRIPTIONS,
    FRIENDLY_FEATURE_GROUPS,
    FRIENDLY_FEATURE_LABELS,
)
from src.history_manager import save_prediction_record
from src.prediction import predict_diagnosis
from src.report_generator import generate_prediction_pdf
from utils.ui import (
    cached_load_feature_stats,
    cached_load_metrics,
    cached_load_model,
    check_model_or_stop,
    get_current_user,
    get_private_owner_id,
    render_disclaimer,
    render_footer,
    render_page_header,
)
from utils.validation import validate_features

render_page_header(
    "Check Your Result",
    "Carefully enter all 30 measurements from your breast cell laboratory report below. Every field starts empty so no guessed or sample values are ever inserted automatically.",
)
render_disclaimer()

if not check_model_or_stop():
    render_footer()
    st.stop()

current_user = get_current_user()
if current_user is None:
    st.info(
        "**Tip:** You are not logged in. Log in (or use the sample **Demo User** account) so your "
        "results are saved privately to **My History**."
    )
    if st.button("Log In / Use Demo Account", type="primary"):
        try:
            st.switch_page("pages/0_Login.py")
        except Exception:
            st.info("Open **Login / Account** from the menu.")
else:
    demo_note = " (Demo Account)" if current_user.get("is_demo") else ""
    st.caption(f"Signed in as **{current_user['name']}**{demo_note} — results will be saved privately to your account history.")

feature_stats = cached_load_feature_stats()
model = cached_load_model()
metrics = None
try:
    metrics = cached_load_metrics()
except FileNotFoundError:
    metrics = None

st.info(
    "**Before you start:** You need all 30 numerical measurements from an appropriate medical "
    "laboratory report (not uploaded images). Please do **not** guess missing numbers. Hover over "
    "the **?** icon next to any box for a plain-English meaning and example."
)

# Clear Form button outside form so it cleanly resets every box to empty (None)
top_c1, top_c2 = st.columns([3, 1.1])
with top_c1:
    st.caption("Match each box to the corresponding value on your laboratory report.")
with top_c2:
    if st.button("Clear Form", width="stretch"):
        for col in FEATURE_NAMES:
            st.session_state[f"user_input_{col}"] = None
        st.session_state["form_cleared_msg"] = "All input boxes have been cleared."
        st.rerun()

if st.session_state.get("form_cleared_msg"):
    st.success(st.session_state.pop("form_cleared_msg"))

# Strictly empty defaults — never insert fake values
for col in FEATURE_NAMES:
    key = f"user_input_{col}"
    if key not in st.session_state:
        st.session_state[key] = None

with st.form("check_result_form"):
    group_tabs = st.tabs([g[0] for g in FRIENDLY_FEATURE_GROUPS])
    entered_values: dict[str, float | None] = {}

    for tab, (group_title, group_desc, feature_keys) in zip(group_tabs, FRIENDLY_FEATURE_GROUPS):
        with tab:
            st.write(group_desc)
            grid = st.columns(2)
            for idx, col_name in enumerate(feature_keys):
                stats = feature_stats[col_name]
                friendly = FRIENDLY_FEATURE_LABELS[col_name]
                example_val = stats["median"]
                f_max = stats["max"]
                if f_max < 0.1:
                    fmt, ex_str = "%.5f", f"{example_val:.5f}"
                elif f_max < 2.0:
                    fmt, ex_str = "%.4f", f"{example_val:.4f}"
                elif f_max < 20.0:
                    fmt, ex_str = "%.3f", f"{example_val:.3f}"
                else:
                    fmt, ex_str = "%.2f", f"{example_val:.2f}"

                with grid[idx % 2]:
                    val = st.number_input(
                        label=f"{friendly}",
                        value=None,
                        min_value=0.0,
                        format=fmt,
                        placeholder=f"Enter number (e.g., {ex_str})",
                        key=f"user_input_{col_name}",
                        help=(
                            f"{FRIENDLY_FEATURE_DESCRIPTIONS[col_name]} "
                            f"Report label: '{col_name}'. "
                            f"Typical range: {stats['min']:.4g} to {stats['max']:.4g}."
                        ),
                    )
                    entered_values[col_name] = val

    st.divider()
    b_col1, b_col2 = st.columns([1.2, 2.8])
    with b_col1:
        submitted = st.form_submit_button("Analyze", type="primary", width="stretch")
    with b_col2:
        st.caption(
            "Saved privately to your account when logged in. Guest checks are never written to shared history."
        )

if submitted:
    missing_fields = [
        f"{FRIENDLY_FEATURE_LABELS[k]} (`{k}`)"
        for k in FEATURE_NAMES
        if entered_values.get(k) is None
    ]
    if missing_fields:
        st.error(
            f"Please complete all 30 measurements before analyzing. "
            f"**{len(missing_fields)} measurement(s) are still empty:**"
        )
        with st.expander(f"Show missing fields ({len(missing_fields)})", expanded=True):
            st.markdown("\n".join(f"- {name}" for name in missing_fields))
    else:
        is_valid, errors, warnings, cleaned = validate_features(entered_values, feature_stats)
        if not is_valid:
            st.error("Please fix the following issues before continuing:")
            for err in errors:
                st.write(f"- {err}")
        else:
            with st.spinner("Analyzing your measurements and preparing your clear explanation..."):
                try:
                    result = predict_diagnosis(
                        features=cleaned,
                        model=model,
                        include_shap=True,
                    )
                    owner_id = get_private_owner_id()
                    if owner_id is not None:
                        record = save_prediction_record(
                            result=result,
                            owner_id=owner_id,
                            input_source="Medical Report Entry",
                        )
                        st.session_state["saved_to_account"] = True
                    else:
                        # Temporary session-only record (NOT persisted to shared disk)
                        shap_exp = result.get("shap_explanation")
                        record = {
                            "id": "GUEST",
                            "timestamp": "Current Session Only",
                            "source_type": "Guest Check (Not Saved)",
                            "predicted_class": result["predicted_class"],
                            "predicted_label": result["predicted_label"],
                            "predicted_code": result["predicted_code"],
                            "benign_probability": result["benign_probability"],
                            "malignant_probability": result["malignant_probability"],
                            "explanation_text": shap_exp["explanation_text"] if shap_exp else "",
                            "top_contributors": (
                                [
                                    {
                                        "feature": str(r["feature"]),
                                        "friendly_label": FRIENDLY_FEATURE_LABELS.get(str(r["feature"]), str(r["feature"]).title()),
                                        "feature_value": float(r["feature_value"]),
                                        "shap_value": float(r["shap_value"]),
                                        "direction": str(r["direction"]),
                                    }
                                    for _, r in shap_exp["contributions"].head(10).iterrows()
                                ]
                                if shap_exp
                                else []
                            ),
                            "features": cleaned,
                        }
                        st.session_state["saved_to_account"] = False

                    pdf_bytes = generate_prediction_pdf(record, metrics=metrics)

                    st.session_state["latest_result"] = result
                    st.session_state["latest_record"] = record
                    st.session_state["latest_pdf_bytes"] = pdf_bytes
                    st.session_state["just_analyzed"] = True

                    try:
                        st.switch_page("pages/4_Prediction_Result.py")
                    except Exception:
                        st.success("Analysis complete! Open **Prediction Result** from the menu.")
                except Exception as exc:
                    st.error(
                        "Sorry, we could not complete the analysis right now. "
                        f"Please verify your numbers and try again. (Details: {exc})"
                    )

render_footer()
