"""Plotly and Matplotlib/Seaborn visualization helpers for EDA, evaluation, and SHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import shap

from config import COLORS, FEATURE_NAMES, FRIENDLY_FEATURE_LABELS, IMAGES_DIR, LABEL_MAP, ensure_directories

# Consistent Matplotlib styling
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": COLORS["navy"],
        "xtick.color": COLORS["slate"],
        "ytick.color": COLORS["slate"],
        "text.color": COLORS["navy"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _apply_plotly_layout(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Apply clean, modern styling consistent across all dashboard charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=COLORS["navy"]), x=0.01),
        height=height,
        margin=dict(l=40, r=24, t=54, b=44),
        paper_bgcolor="white",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=COLORS["navy"], size=12),
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor=COLORS["card_border"],
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    return fig


# ---------------------------------------------------------------------------
# Plotly Interactive Charts (used by Streamlit Dashboard)
# ---------------------------------------------------------------------------


def plotly_class_distribution(df: pd.DataFrame) -> go.Figure:
    """Interactive bar chart of Benign vs Malignant sample counts."""
    counts = df["diagnosis"].value_counts().reindex(["Benign", "Malignant"]).reset_index()
    counts.columns = ["Diagnosis", "Count"]
    counts["Percentage"] = counts["Count"] / counts["Count"].sum() * 100

    fig = px.bar(
        counts,
        x="Diagnosis",
        y="Count",
        color="Diagnosis",
        color_discrete_map={"Benign": COLORS["benign"], "Malignant": COLORS["malignant"]},
        text=counts.apply(lambda r: f"{r['Count']} ({r['Percentage']:.1f}%)", axis=1),
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_layout(showlegend=False, yaxis_title="Number of Samples", xaxis_title="")
    fig.update_yaxes(range=[0, counts["Count"].max() * 1.18])
    return _apply_plotly_layout(fig, "Dataset Diagnosis Distribution (n = 569)", height=360)


def plotly_probability_bar(benign_prob: float, malignant_prob: float) -> go.Figure:
    """Horizontal probability comparison bar chart for a single prediction."""
    data = pd.DataFrame(
        {
            "Diagnosis": ["Benign (Non-cancerous)", "Malignant (Cancerous)"],
            "Probability (%)": [benign_prob * 100, malignant_prob * 100],
            "Color": [COLORS["benign"], COLORS["malignant"]],
        }
    )
    fig = go.Figure(
        go.Bar(
            x=data["Probability (%)"],
            y=data["Diagnosis"],
            orientation="h",
            marker_color=data["Color"],
            text=[f"{p:.2f}%" for p in data["Probability (%)"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Predicted Probability (%)", yaxis_title="", showlegend=False)
    fig.update_xaxes(range=[0, 114])
    return _apply_plotly_layout(fig, "Model Probability Output", height=250)


def plotly_confusion_matrix(cm_matrix: list[list[int]], labels: list[str]) -> go.Figure:
    """Interactive confusion matrix heatmap."""
    z = np.asarray(cm_matrix)
    total = z.sum()
    annotations = []
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            val = z[i, j]
            pct = val / total * 100 if total > 0 else 0
            text_color = "white" if val > z.max() * 0.55 else COLORS["navy"]
            annotations.append(
                dict(
                    x=labels[j],
                    y=labels[i],
                    text=f"<b>{cell_names[i][j]}: {val}</b><br>({pct:.1f}%)",
                    showarrow=False,
                    font=dict(color=text_color, size=14),
                )
            )

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=[[0, "#F0FDFA"], [0.4, "#5EEAD4"], [1, "#0F766E"]],
            showscale=True,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        annotations=annotations,
        xaxis_title="Predicted Diagnosis",
        yaxis_title="Actual Diagnosis",
        yaxis_autorange="reversed",
    )
    return _apply_plotly_layout(fig, "Confusion Matrix (Unseen Test Set)", height=400)


def plotly_roc_curve(fpr: list[float], tpr: list[float], roc_auc: float) -> go.Figure:
    """Interactive ROC curve for Malignant class detection."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"SVM Pipeline (AUC = {roc_auc:.4f})",
            line=dict(color=COLORS["primary"], width=3),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier (AUC = 0.5000)",
            line=dict(color=COLORS["muted"], width=2, dash="dash"),
        )
    )
    fig.update_layout(
        xaxis_title="False Positive Rate (1 − Specificity)",
        yaxis_title="True Positive Rate (Recall / Sensitivity)",
        legend=dict(x=0.45, y=0.12),
    )
    fig.update_xaxes(range=[-0.02, 1.02])
    fig.update_yaxes(range=[-0.02, 1.04])
    return _apply_plotly_layout(fig, "ROC Curve — Malignant (Positive Class)", height=400)


def plotly_pr_curve(recall: list[float], precision: list[float], avg_precision: float) -> go.Figure:
    """Interactive Precision-Recall curve for Malignant class detection."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"SVM Pipeline (AP = {avg_precision:.4f})",
            line=dict(color="#0284C7", width=3),
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.12)",
        )
    )
    fig.update_layout(
        xaxis_title="Recall (Sensitivity)",
        yaxis_title="Precision",
        legend=dict(x=0.12, y=0.12),
    )
    fig.update_xaxes(range=[-0.02, 1.02])
    fig.update_yaxes(range=[0.0, 1.05])
    return _apply_plotly_layout(fig, "Precision–Recall Curve — Malignant Class", height=400)


def plotly_shap_importance_bar(importance_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Interactive horizontal bar chart of Top N features by mean |SHAP value|."""
    top_df = importance_df.head(top_n).sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top_df["mean_abs_shap"],
            y=top_df["feature"],
            orientation="h",
            marker=dict(
                color=top_df["mean_abs_shap"],
                colorscale=[[0, "#99F6E4"], [1, "#0F766E"]],
            ),
            text=[f"{v:.4f}" for v in top_df["mean_abs_shap"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Mean |SHAP Value| (avg. impact on Malignant probability)",
        yaxis_title="",
        showlegend=False,
    )
    fig.update_xaxes(range=[0, top_df["mean_abs_shap"].max() * 1.22])
    return _apply_plotly_layout(fig, f"Top {top_n} Most Important Features (Global SHAP)", height=420)


def plotly_single_shap_waterfall(contributions: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Diverging horizontal bar chart showing positive and negative SHAP contributions."""
    top_df = contributions.head(top_n).sort_values("shap_value", ascending=True)
    bar_colors = [
        COLORS["malignant"] if val > 0 else COLORS["benign"] for val in top_df["shap_value"]
    ]
    fig = go.Figure(
        go.Bar(
            x=top_df["shap_value"],
            y=top_df["feature"],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v:+.4f}" for v in top_df["shap_value"]],
            textposition="outside",
            customdata=top_df[["feature_value", "direction"]].values,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Input Value: %{customdata[0]:.4g}<br>"
                "SHAP Contribution: %{x:+.4f}<br>"
                "Effect: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    max_abs = max(float(np.abs(top_df["shap_value"]).max()), 0.01)
    fig.add_vline(x=0, line_width=1.5, line_color=COLORS["navy"])
    fig.update_layout(
        xaxis_title="SHAP Value (← toward Benign | toward Malignant →)",
        yaxis_title="",
        showlegend=False,
    )
    fig.update_xaxes(range=[-max_abs * 1.28, max_abs * 1.28])
    return _apply_plotly_layout(fig, f"Top {top_n} Feature Contributions for This Prediction", height=440)


def plotly_friendly_shap_chart(contributions: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Plain-English horizontal bar chart showing which measurements shaped the result."""
    top_df = contributions.head(top_n).copy()
    top_df["friendly"] = [
        FRIENDLY_FEATURE_LABELS.get(str(f), str(f).title()) for f in top_df["feature"]
    ]
    top_df = top_df.sort_values("shap_value", ascending=True)
    bar_colors = [
        COLORS["malignant"] if val > 0 else COLORS["benign"] for val in top_df["shap_value"]
    ]
    fig = go.Figure(
        go.Bar(
            x=top_df["shap_value"] * 100,
            y=top_df["friendly"],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v * 100:+.1f}%" for v in top_df["shap_value"]],
            textposition="outside",
            customdata=top_df[["feature_value", "feature"]].values,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Report field: %{customdata[1]}<br>"
                "Your value: %{customdata[0]:.4g}<br>"
                "Effect on Malignant chance: %{x:+.1f}%<extra></extra>"
            ),
        )
    )
    max_abs = max(float(np.abs(top_df["shap_value"] * 100).max()), 1.0)
    fig.add_vline(x=0, line_width=1.5, line_color=COLORS["navy"])
    fig.update_layout(
        xaxis_title="Impact on Result (← More likely Benign | More likely Malignant →)",
        yaxis_title="",
        showlegend=False,
    )
    fig.update_xaxes(range=[-max_abs * 1.32, max_abs * 1.32])
    return _apply_plotly_layout(fig, f"Top {top_n} Measurements That Influenced Your Result", height=430)


def plotly_feature_distribution(df: pd.DataFrame, feature: str) -> go.Figure:
    """Interactive histogram/box comparison of a feature by diagnosis class."""
    fig = px.histogram(
        df,
        x=feature,
        color="diagnosis",
        barmode="overlay",
        marginal="box",
        opacity=0.68,
        color_discrete_map={"Benign": COLORS["benign"], "Malignant": COLORS["malignant"]},
        labels={"diagnosis": "Diagnosis"},
    )
    return _apply_plotly_layout(fig, f"Distribution of '{feature}' by Diagnosis", height=390)


def plotly_correlation_heatmap(df: pd.DataFrame, features: list[str] | None = None) -> go.Figure:
    """Interactive correlation heatmap for selected or mean features."""
    cols = features if features is not None else FEATURE_NAMES[:10]
    corr = df[cols].corr()
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=cols,
            y=cols,
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9),
            hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(yaxis_autorange="reversed")
    return _apply_plotly_layout(fig, "Feature Correlation Matrix", height=520)


def plotly_probability_gauge(malignant_prob: float) -> go.Figure:
    """Clean clinical-style gauge meter displaying Malignant probability score."""
    pct = malignant_prob * 100
    bar_color = COLORS["malignant"] if pct >= 50 else COLORS["benign"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number=dict(suffix="%", font=dict(size=30, color=COLORS["navy"])),
            title=dict(text="Malignant Probability Score", font=dict(size=13, color=COLORS["slate"])),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=COLORS["muted"]),
                bar=dict(color=bar_color, thickness=0.28),
                bgcolor="#F1F5F9",
                borderwidth=0,
                steps=[
                    dict(range=[0, 30], color="#DCFCE7"),
                    dict(range=[30, 50], color="#FEF9C3"),
                    dict(range=[50, 70], color="#FFEDD5"),
                    dict(range=[70, 100], color="#FEE2E2"),
                ],
                threshold=dict(
                    line=dict(color=COLORS["navy"], width=3),
                    thickness=0.82,
                    value=50,
                ),
            ),
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=24, r=24, t=42, b=16),
        paper_bgcolor="white",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif"),
    )
    return fig


def plotly_feature_scatter(df: pd.DataFrame, x_feat: str, y_feat: str) -> go.Figure:
    """Interactive 2D scatter comparison of any two diagnostic features by class."""
    fig = px.scatter(
        df,
        x=x_feat,
        y=y_feat,
        color="diagnosis",
        color_discrete_map={"Benign": COLORS["benign"], "Malignant": COLORS["malignant"]},
        opacity=0.72,
        labels={"diagnosis": "Diagnosis"},
        hover_data=["diagnosis_code"],
    )
    fig.update_traces(marker=dict(size=7.5, line=dict(width=0.5, color="white")))
    return _apply_plotly_layout(fig, f"{x_feat.title()} vs {y_feat.title()}", height=430)


def plotly_feature_violin(df: pd.DataFrame, feature: str) -> go.Figure:
    """Interactive violin + box plot comparing Benign vs Malignant distributions."""
    fig = px.violin(
        df,
        x="diagnosis",
        y=feature,
        color="diagnosis",
        box=True,
        points="outliers",
        color_discrete_map={"Benign": COLORS["benign"], "Malignant": COLORS["malignant"]},
        labels={"diagnosis": "Diagnosis"},
    )
    fig.update_layout(showlegend=False, xaxis_title="")
    return _apply_plotly_layout(fig, f"Violin & Box Comparison — {feature.title()}", height=390)


def plotly_outlier_summary(df: pd.DataFrame, features: list[str] | None = None) -> tuple[go.Figure, pd.DataFrame]:
    """Compute IQR-based outlier counts per feature and return bar chart + summary table."""
    cols = features if features is not None else FEATURE_NAMES
    rows = []
    for col in cols:
        s = df[col].astype(float)
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        n_out = int(((s < low) | (s > high)).sum())
        rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 4),
                "Q3": round(q3, 4),
                "Lower Fence": round(low, 4),
                "Upper Fence": round(high, 4),
                "Outlier Count": n_out,
                "Outlier %": round(n_out / len(df) * 100, 2),
            }
        )
    out_df = pd.DataFrame(rows).sort_values("Outlier Count", ascending=False).reset_index(drop=True)
    top_out = out_df.head(15).sort_values("Outlier Count", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top_out["Outlier Count"],
            y=top_out["Feature"],
            orientation="h",
            marker=dict(
                color=top_out["Outlier Count"],
                colorscale=[[0, "#BAE6FD"], [0.5, "#0284C7"], [1, "#0B1F3A"]],
            ),
            text=[f"{c} ({p:.1f}%)" for c, p in zip(top_out["Outlier Count"], top_out["Outlier %"])],
            textposition="outside",
        )
    )
    fig.update_layout(xaxis_title="Number of IQR Outliers (1.5 × IQR rule)", yaxis_title="", showlegend=False)
    fig.update_xaxes(range=[0, max(int(top_out["Outlier Count"].max()), 1) * 1.28])
    return _apply_plotly_layout(fig, "Top 15 Features by Statistical Outlier Count (IQR Rule)", height=460), out_df


def plotly_kernel_comparison(kernel_comparison: dict[str, dict[str, Any]]) -> go.Figure:
    """Bar chart with error bars comparing GridSearchCV mean ROC-AUC per SVM kernel."""
    items = sorted(
        kernel_comparison.items(),
        key=lambda kv: kv[1]["mean_cv_roc_auc"],
        reverse=True,
    )
    kernels = [k.upper() for k, _ in items]
    means = [v["mean_cv_roc_auc"] for _, v in items]
    stds = [v["std_cv_roc_auc"] for _, v in items]
    bar_colors = [COLORS["primary"] if i == 0 else COLORS["sky"] for i in range(len(kernels))]

    fig = go.Figure(
        go.Bar(
            x=kernels,
            y=means,
            error_y=dict(type="data", array=stds, visible=True, color=COLORS["navy"]),
            marker_color=bar_colors,
            text=[f"{m:.4f}" for m in means],
            textposition="outside",
        )
    )
    min_y = max(0.95, min(means) - 0.015)
    fig.update_layout(yaxis_title="Mean 5-Fold CV ROC-AUC", xaxis_title="SVM Kernel", showlegend=False)
    fig.update_yaxes(range=[min_y, 1.005])
    return _apply_plotly_layout(fig, "GridSearchCV Kernel Performance (± 1 Std Dev)", height=340)


def plotly_shap_dependence(
    shap_values: np.ndarray,
    sample_df: pd.DataFrame,
    feature: str,
    true_labels: np.ndarray | None = None,
) -> go.Figure:
    """Interactive SHAP dependence plot (feature value vs its SHAP contribution)."""
    idx = FEATURE_NAMES.index(feature)
    plot_df = pd.DataFrame(
        {
            "Feature Value": sample_df[feature].to_numpy(dtype=float),
            "SHAP Value": shap_values[:, idx],
        }
    )
    if true_labels is not None:
        plot_df["True Diagnosis"] = [LABEL_MAP[int(v)] for v in true_labels]
        fig = px.scatter(
            plot_df,
            x="Feature Value",
            y="SHAP Value",
            color="True Diagnosis",
            color_discrete_map={"Benign": COLORS["benign"], "Malignant": COLORS["malignant"]},
            opacity=0.82,
        )
    else:
        fig = px.scatter(plot_df, x="Feature Value", y="SHAP Value", color_discrete_sequence=[COLORS["primary"]])
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["muted"])
    fig.update_traces(marker=dict(size=9, line=dict(width=0.6, color="white")))
    return _apply_plotly_layout(fig, f"SHAP Dependence — {feature.title()}", height=390)


# ---------------------------------------------------------------------------
# Matplotlib / SHAP Figures (used in Streamlit SHAP page & static exports)
# ---------------------------------------------------------------------------


def create_shap_summary_figure(
    shap_values: np.ndarray,
    sample_df: pd.DataFrame,
    max_display: int = 15,
    title: str = "SHAP Summary Plot (Beeswarm) — Impact on Malignant Probability",
) -> plt.Figure:
    """Render genuine SHAP beeswarm summary plot as a Matplotlib Figure."""
    plt.close("all")
    shap.summary_plot(
        shap_values,
        sample_df,
        max_display=max_display,
        show=False,
        plot_size=(9.5, 6.2),
    )
    fig = plt.gcf()
    fig.suptitle(title, fontsize=12.5, fontweight="bold", color=COLORS["navy"], y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def create_shap_bar_figure(
    shap_values: np.ndarray,
    sample_df: pd.DataFrame,
    max_display: int = 10,
) -> plt.Figure:
    """Render SHAP global feature importance bar plot."""
    plt.close("all")
    shap.summary_plot(
        shap_values,
        sample_df,
        plot_type="bar",
        max_display=max_display,
        show=False,
        plot_size=(9.0, 5.2),
        color=COLORS["primary"],
    )
    fig = plt.gcf()
    fig.suptitle(
        f"Top {max_display} Features by Mean |SHAP Value|",
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["navy"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def create_shap_waterfall_figure(
    shap_row: np.ndarray,
    expected_value: float,
    instance_values: np.ndarray,
    feature_names: list[str],
    max_display: int = 12,
) -> plt.Figure:
    """Render native SHAP waterfall plot for a single patient prediction."""
    plt.close("all")
    explanation = shap.Explanation(
        values=np.asarray(shap_row, dtype=float),
        base_values=float(expected_value),
        data=np.asarray(instance_values, dtype=float),
        feature_names=feature_names,
    )
    fig = plt.figure(figsize=(9.5, 6.0))
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def export_static_figures(
    df: pd.DataFrame,
    metrics: dict[str, Any],
    shap_artifacts: dict[str, Any],
    output_dir: Path = IMAGES_DIR,
) -> list[Path]:
    """Generate and save high-resolution EDA, evaluation, and SHAP PNGs for README/reports."""
    ensure_directories()
    saved_paths: list[Path] = []

    # 1. Diagnosis Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df["diagnosis"].value_counts().reindex(["Benign", "Malignant"])
    bars = ax.bar(counts.index, counts.values, color=[COLORS["benign"], COLORS["malignant"]], width=0.55)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 8,
            f"{val} ({val / len(df) * 100:.1f}%)",
            ha="center",
            fontweight="bold",
        )
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of Samples")
    ax.set_title("Wisconsin Breast Cancer Dataset — Diagnosis Distribution")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p = output_dir / "class_distribution.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 2. Correlation Heatmap (Mean Features)
    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    corr = df[FEATURE_NAMES[:10]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap — Mean Tumor Features")
    p = output_dir / "correlation_heatmap.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 3. Key Feature Distributions (radius, texture, area)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, feat in zip(axes, ["mean radius", "mean texture", "mean area"]):
        for label_val, color in [(0, COLORS["benign"]), (1, COLORS["malignant"])]:
            subset = df[df["target"] == label_val][feat]
            ax.hist(subset, bins=24, alpha=0.62, color=color, label=LABEL_MAP[label_val], density=True)
        ax.set_title(f"{feat.title()} Distribution")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p = output_dir / "feature_distributions.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 4. Pairplot of top discriminative mean features
    pair_cols = ["mean radius", "mean perimeter", "mean area", "mean concave points", "diagnosis"]
    g = sns.pairplot(
        df[pair_cols],
        hue="diagnosis",
        palette={"Benign": COLORS["benign"], "Malignant": COLORS["malignant"]},
        diag_kind="kde",
        plot_kws={"alpha": 0.55, "s": 22},
    )
    g.fig.suptitle("Pair Plot — Key Diagnostic Features", y=1.02, fontweight="bold")
    p = output_dir / "pairplot_selected_features.png"
    g.fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(g.fig)
    saved_paths.append(p)

    # 5. Confusion Matrix
    cm = np.asarray(metrics["confusion_matrix"]["matrix"])
    labels = metrics["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={"size": 14, "weight": "bold"})
    ax.set_xlabel("Predicted Diagnosis")
    ax.set_ylabel("Actual Diagnosis")
    ax.set_title("SVM Confusion Matrix (Unseen Test Set)")
    p = output_dir / "confusion_matrix.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 6. ROC & PR Curves side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(
        metrics["roc_curve"]["fpr"],
        metrics["roc_curve"]["tpr"],
        color=COLORS["primary"],
        lw=2.5,
        label=f"SVM (AUC = {metrics['roc_auc']:.4f})",
    )
    axes[0].plot([0, 1], [0, 1], "--", color=COLORS["muted"], label="Random (AUC = 0.5000)")
    axes[0].set_title("ROC Curve — Malignant Class")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        metrics["pr_curve"]["recall"],
        metrics["pr_curve"]["precision"],
        color="#0284C7",
        lw=2.5,
        label=f"SVM (AP = {metrics['average_precision']:.4f})",
    )
    axes[1].set_title("Precision–Recall Curve — Malignant Class")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p = output_dir / "roc_pr_curves.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 7. SHAP Summary Plot
    fig = create_shap_summary_figure(
        shap_artifacts["shap_values"],
        shap_artifacts["sample_data"],
        max_display=15,
    )
    p = output_dir / "shap_summary.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 8. SHAP Feature Importance Bar
    fig = create_shap_bar_figure(
        shap_artifacts["shap_values"],
        shap_artifacts["sample_data"],
        max_display=10,
    )
    p = output_dir / "shap_feature_importance.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    return saved_paths
