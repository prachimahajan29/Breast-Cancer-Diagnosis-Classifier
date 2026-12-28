"""Professional PDF diagnostic research report generator using ReportLab."""

from __future__ import annotations

import io
import re
from datetime import datetime
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import COLORS, DISCLAIMER_TEXT, FEATURE_NAMES


def _strip_markdown(text: str) -> str:
    """Remove simple inline markdown markers (**bold**, `code`) for clean PDF text."""
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", text)
    return text


def _build_probability_chart_png(benign_prob: float, malignant_prob: float) -> io.BytesIO:
    """Render a crisp horizontal probability comparison bar chart as PNG bytes."""
    fig, ax = plt.subplots(figsize=(6.2, 1.85), dpi=160)
    labels = ["Malignant (M)", "Benign (B)"]
    vals = [malignant_prob * 100, benign_prob * 100]
    bar_colors = [COLORS["malignant"], COLORS["benign"]]

    bars = ax.barh(labels, vals, color=bar_colors, height=0.52)
    for bar, v in zip(bars, vals):
        ax.text(
            min(v + 2.0, 101.0),
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f}%",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=COLORS["navy"],
        )

    ax.set_xlim(0, 114)
    ax.set_xlabel("Model Probability Output (%)", fontsize=8.5, color=COLORS["slate"])
    ax.set_title("Class Probability Estimates (Platt-scaled SVM)", fontsize=9.5, fontweight="bold", color=COLORS["navy"], loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="both", labelsize=8.5, colors=COLORS["navy"])
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _build_shap_chart_png(top_contributors: list[dict[str, Any]]) -> io.BytesIO | None:
    """Render a crisp diverging SHAP contribution bar chart as PNG bytes."""
    if not top_contributors:
        return None
    items = list(reversed(top_contributors[:10]))
    feats = [i.get("friendly_label") or i["feature"] for i in items]
    vals = [float(i["shap_value"]) for i in items]
    bar_colors = [COLORS["malignant"] if v > 0 else COLORS["benign"] for v in vals]

    fig, ax = plt.subplots(figsize=(6.4, 3.1), dpi=160)
    bars = ax.barh(feats, vals, color=bar_colors, height=0.62)
    max_abs = max(abs(v) for v in vals) if vals else 0.01
    max_abs = max(max_abs, 0.01)

    for bar, v in zip(bars, vals):
        offset = max_abs * 0.04 if v >= 0 else -max_abs * 0.04
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.4f}", va="center", ha=ha, fontsize=7.5, color=COLORS["navy"])

    ax.axvline(0, color=COLORS["navy"], linewidth=1.0)
    ax.set_xlim(-max_abs * 1.38, max_abs * 1.38)
    ax.set_xlabel("SHAP Value (← toward Benign | toward Malignant →)", fontsize=8, color=COLORS["slate"])
    ax.set_title("Top Feature Contributions (SHAP KernelExplainer)", fontsize=9.5, fontweight="bold", color=COLORS["navy"], loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="y", labelsize=8, colors=COLORS["navy"])
    ax.tick_params(axis="x", labelsize=7.5, colors=COLORS["slate"])
    ax.grid(axis="x", linestyle="--", alpha=0.3, color="#94A3B8")
    ax.set_axisbelow(True)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_prediction_pdf(
    record: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> bytes:
    """Generate a professional, downloadable PDF report for a single prediction.

    Accepts a history record dict (or normalized prediction dict) and optional
    model evaluation metadata, returning raw PDF bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title="Breast Cancer Diagnosis Classifier — Analysis Report",
        author="Breast Cancer Diagnosis Classifier (Educational ML Project)",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor(COLORS["navy"])
    teal = colors.HexColor(COLORS["primary"])
    slate = colors.HexColor(COLORS["slate"])
    border = colors.HexColor(COLORS["card_border"])
    soft_blue = colors.HexColor(COLORS["soft_blue"])

    predicted_class = int(record["predicted_class"])
    pred_label = str(record["predicted_label"])
    pred_code = str(record.get("predicted_code", "M" if predicted_class == 1 else "B"))
    benign_prob = float(record["benign_probability"])
    malignant_prob = float(record["malignant_probability"])
    timestamp = str(record.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    rec_id = str(record.get("id", "LIVE"))
    source_type = str(record.get("source_type", "Manual Entry"))

    accent_hex = COLORS["malignant"] if predicted_class == 1 else COLORS["benign"]
    accent_bg_hex = COLORS["malignant_bg"] if predicted_class == 1 else COLORS["benign_bg"]
    accent_color = colors.HexColor(accent_hex)
    accent_bg = colors.HexColor(accent_bg_hex)

    h_title = ParagraphStyle(
        "HeroTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16.5,
        textColor=colors.white,
        leading=20,
        spaceAfter=3,
    )
    h_sub = ParagraphStyle(
        "HeroSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#CBD5E1"),
        leading=12,
    )
    sec_style = ParagraphStyle(
        "SecHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=navy,
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyClean",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.7,
        textColor=colors.HexColor("#1E293B"),
        leading=13,
    )
    small_muted = ParagraphStyle(
        "SmallMuted",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.4,
        textColor=slate,
        leading=10,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        textColor=colors.HexColor("#78350F"),
        leading=11,
    )

    story: list[Any] = []

    # Header Banner
    banner = Table(
        [
            [
                Paragraph("BREAST CANCER DIAGNOSIS CLASSIFIER", h_title),
                Paragraph(
                    f"<b>Report ID:</b> {rec_id}<br/><b>Generated:</b> {timestamp}<br/><b>Input:</b> {source_type}",
                    ParagraphStyle("MetaRight", parent=h_sub, alignment=TA_LEFT, fontSize=7.8, leading=10.5),
                ),
            ],
            [
                Paragraph("AI-Powered Breast Tumor Classification · SVM + SHAP Explainable AI Report", h_sub),
                "",
            ],
        ],
        colWidths=[12.2 * cm, 5.6 * cm],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("LINEBELOW", (0, -1), (-1, -1), 3, teal),
                ("SPAN", (0, 1), (1, 1)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.35 * cm))

    # Disclaimer Callout
    disc_tbl = Table(
        [[Paragraph(f"<b>EDUCATIONAL &amp; RESEARCH DISCLAIMER:</b> {DISCLAIMER_TEXT}", disclaimer_style)]],
        colWidths=[17.8 * cm],
    )
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(COLORS["warning_bg"])),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#FCD34D")),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, colors.HexColor(COLORS["warning"])),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(disc_tbl)
    story.append(Spacer(1, 0.32 * cm))

    # Result Summary Card
    res_tbl = Table(
        [
            [
                Paragraph(
                    f"<font size='7.5' color='#475569'><b>EXPERIMENTAL MODEL CLASSIFICATION</b></font><br/>"
                    f"<font size='16' color='{accent_hex}'><b>{pred_label.upper()} ({pred_code})</b></font><br/>"
                    f"<font size='8' color='#334155'>Probability estimates reflect model output only, not medical certainty.</font>",
                    body_style,
                ),
                Paragraph(
                    f"<font size='7.5' color='#475569'><b>BENIGN PROBABILITY</b></font><br/>"
                    f"<font size='13' color='{COLORS['benign']}'><b>{benign_prob * 100:.2f}%</b></font>",
                    ParagraphStyle("C1", parent=body_style, alignment=TA_CENTER),
                ),
                Paragraph(
                    f"<font size='7.5' color='#475569'><b>MALIGNANT PROBABILITY</b></font><br/>"
                    f"<font size='13' color='{COLORS['malignant']}'><b>{malignant_prob * 100:.2f}%</b></font>",
                    ParagraphStyle("C2", parent=body_style, alignment=TA_CENTER),
                ),
            ]
        ],
        colWidths=[10.2 * cm, 3.8 * cm, 3.8 * cm],
    )
    res_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), accent_bg),
                ("BOX", (0, 0), (-1, -1), 0.8, border),
                ("LINEBEFORE", (0, 0), (0, -1), 4.5, accent_color),
                ("LINEBEFORE", (1, 0), (1, -1), 0.5, border),
                ("LINEBEFORE", (2, 0), (2, -1), 0.5, border),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(res_tbl)
    story.append(Spacer(1, 0.28 * cm))

    # Probability Chart
    prob_png = _build_probability_chart_png(benign_prob, malignant_prob)
    story.append(Image(prob_png, width=16.5 * cm, height=4.8 * cm))

    # SHAP Explanation Section
    top_contributors = record.get("top_contributors") or []
    explanation_text = str(record.get("explanation_text") or "")

    story.append(Paragraph("SHAP Explainable AI Analysis", sec_style))
    story.append(HRFlowable(width="100%", thickness=0.7, color=border, spaceAfter=6))

    if explanation_text:
        story.append(Paragraph(_strip_markdown(explanation_text), body_style))
        story.append(Spacer(1, 0.22 * cm))

    if top_contributors:
        shap_png = _build_shap_chart_png(top_contributors)
        if shap_png is not None:
            story.append(Image(shap_png, width=16.6 * cm, height=7.6 * cm))
            story.append(Spacer(1, 0.18 * cm))

        tbl_rows = [["Rank", "Measurement", "Your Value", "Effect (%)", "Direction"]]
        for idx, item in enumerate(top_contributors[:10], start=1):
            disp_name = item.get("friendly_label") or item["feature"]
            tbl_rows.append(
                [
                    str(idx),
                    disp_name,
                    f"{float(item['feature_value']):.4f}",
                    f"{float(item['shap_value']) * 100:+.1f}%",
                    "More likely Malignant" if float(item["shap_value"]) > 0 else "More likely Benign" if float(item["shap_value"]) < 0 else "Little effect",
                ]
            )
        shap_tbl = Table(tbl_rows, colWidths=[1.2 * cm, 6.2 * cm, 2.7 * cm, 2.6 * cm, 5.1 * cm])
        shap_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("FONTSIZE", (0, 1), (-1, -1), 7.8),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, soft_blue]),
                    ("GRID", (0, 0), (-1, -1), 0.4, border),
                    ("ALIGN", (0, 0), (0, -1), "CENTER"),
                    ("ALIGN", (2, 1), (3, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(shap_tbl)
    else:
        story.append(
            Paragraph(
                "SHAP feature attributions were not computed for this specific run. "
                "Re-run analysis with SHAP enabled to view local feature contributions.",
                body_style,
            )
        )

    # Model Information & Performance Summary
    story.append(Paragraph("Model Information & Test-Set Performance", sec_style))
    story.append(HRFlowable(width="100%", thickness=0.7, color=border, spaceAfter=6))

    if metrics:
        bp = metrics.get("best_params", {})
        kernel = str(bp.get("classifier__kernel", "rbf")).upper()
        c_val = bp.get("classifier__C", "N/A")
        gamma = bp.get("classifier__gamma", "N/A")
        model_rows = [
            ["Algorithm", f"Support Vector Machine ({kernel} Kernel) + StandardScaler Pipeline", "Accuracy", f"{metrics['accuracy']*100:.2f}%"],
            ["Best Hyperparams", f"C={c_val}, gamma={gamma}", "Precision", f"{metrics['precision']*100:.2f}%"],
            ["CV Strategy", f"{metrics.get('cv_folds', 5)}-fold StratifiedKFold (ROC-AUC={metrics.get('best_cv_roc_auc', 0):.4f})", "Recall (Sens.)", f"{metrics['recall']*100:.2f}%"],
            ["Train / Test Split", f"{metrics.get('train_samples', 'N/A')} / {metrics.get('test_samples', 'N/A')} (stratified, seed=42)", "F1 / ROC-AUC", f"{metrics['f1_score']:.4f} / {metrics['roc_auc']:.4f}"],
        ]
    else:
        model_rows = [
            ["Algorithm", "Support Vector Machine (RBF Kernel) Pipeline", "Dataset", "Wisconsin Breast Cancer (569 x 30)"],
        ]

    meta_tbl = Table(model_rows, colWidths=[3.3 * cm, 7.2 * cm, 2.9 * cm, 4.4 * cm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("BACKGROUND", (0, 0), (0, -1), soft_blue),
                ("BACKGROUND", (2, 0), (2, -1), soft_blue),
                ("TEXTCOLOR", (0, 0), (-1, -1), navy),
                ("GRID", (0, 0), (-1, -1), 0.4, border),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(meta_tbl)

    # Submitted Feature Values (Compact 3-column summary table)
    features = record.get("features") or {}
    if features:
        story.append(Paragraph("Submitted Diagnostic Feature Values (30 Inputs)", sec_style))
        story.append(HRFlowable(width="100%", thickness=0.7, color=border, spaceAfter=5))

        feat_rows = [["Mean Features", "Val", "Std. Error Features", "Val", "Worst Features", "Val"]]
        for i in range(10):
            f_m = FEATURE_NAMES[i]
            f_s = FEATURE_NAMES[i + 10]
            f_w = FEATURE_NAMES[i + 20]
            feat_rows.append(
                [
                    f_m,
                    f"{float(features.get(f_m, 0)):.4g}",
                    f_s,
                    f"{float(features.get(f_s, 0)):.4g}",
                    f_w,
                    f"{float(features.get(f_w, 0)):.4g}",
                ]
            )
        feat_tbl = Table(feat_rows, colWidths=[3.7 * cm, 2.0 * cm, 4.1 * cm, 2.0 * cm, 4.0 * cm, 2.0 * cm])
        feat_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), teal),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 6.9),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.3, border),
                    ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                    ("ALIGN", (3, 1), (3, -1), "RIGHT"),
                    ("ALIGN", (5, 1), (5, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(feat_tbl)

    story.append(Spacer(1, 0.35 * cm))
    story.append(HRFlowable(width="100%", thickness=0.6, color=border, spaceAfter=4))
    story.append(
        Paragraph(
            "Breast Cancer Diagnosis Classifier · Machine Learning | Python | SVM | SHAP | Streamlit · "
            "Educational and Research Project. Generated automatically without storing personal patient identifiers.",
            small_muted,
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
