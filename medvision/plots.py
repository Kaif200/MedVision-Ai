"""Plotly figure builders shared by the Streamlit dashboard and the evaluation notebook."""
from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import MODEL_LABELS

# unslop: one accent used sparingly, the rest are neutral greys of varying lightness
ACCENT = "#1d4ed8"
PALETTE = [ACCENT, "#6b7280", "#9ca3af", "#4b5563", "#c0c5cd", "#374151", "#adb3bd"]
NEUTRAL_LAYOUT = dict(template="plotly_white", font=dict(family="Inter, Segoe UI, sans-serif", size=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")


def _label(m):
    return MODEL_LABELS.get(m, m)


def confusion_fig(cm, classes, title="Confusion matrix"):
    import numpy as np
    cm = np.array(cm)
    norm = cm / cm.sum(1, keepdims=True).clip(1)
    text = [[f"{cm[i, j]}<br>{norm[i, j]:.1%}" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
    fig = go.Figure(go.Heatmap(z=norm, x=classes, y=classes, text=text, texttemplate="%{text}", colorscale=[[0, "#f6f7f9"], [1, "#1d4ed8"]],
                               zmin=0, zmax=1, showscale=False))
    fig.update_layout(**NEUTRAL_LAYOUT, title=title, xaxis_title="Predicted", yaxis_title="True", yaxis_autorange="reversed",
                      height=380, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def roc_pr_fig(metrics_by_model: dict, classes, positive: int | None):
    """metrics_by_model: {model: metrics dict with 'curves'}. Binary -> positive class; multi -> macro skipped, class 0."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC", "Precision-Recall"))
    k = str(positive if positive is not None else 0)
    for i, (m, met) in enumerate(sorted(metrics_by_model.items(), key=lambda kv: -kv[1]["roc_auc"])):  # best model gets the accent
        cv = met["curves"]
        roc, pr = cv["roc"].get(k) or cv["roc"].get(int(k)), cv["pr"].get(k) or cv["pr"].get(int(k))
        if not roc:
            continue
        c = PALETTE[i % len(PALETTE)]
        fig.add_scatter(x=roc["fpr"], y=roc["tpr"], name=f"{_label(m)} (AUC {met['roc_auc']:.3f})", line=dict(color=c), row=1, col=1)
        fig.add_scatter(x=pr["recall"], y=pr["precision"], name=_label(m), line=dict(color=c), showlegend=False, row=1, col=2)
    fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color="grey"), showlegend=False, row=1, col=1)
    fig.update_xaxes(title_text="False positive rate", row=1, col=1)
    fig.update_yaxes(title_text="True positive rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    fig.update_layout(**NEUTRAL_LAYOUT, height=400, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    return fig


def training_curves_fig(histories: dict):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Loss (solid=train, dashed=val)", "Accuracy"))
    for i, (m, h) in enumerate(sorted(histories.items(), key=lambda kv: -kv[1][-1]["val_acc"])):
        c = PALETTE[i % len(PALETTE)]
        ep = [r["epoch"] for r in h]
        fig.add_scatter(x=ep, y=[r["train_loss"] for r in h], name=_label(m), line=dict(color=c), legendgroup=m, row=1, col=1)
        fig.add_scatter(x=ep, y=[r["val_loss"] for r in h], line=dict(color=c, dash="dash"), showlegend=False, legendgroup=m, row=1, col=1)
        fig.add_scatter(x=ep, y=[r["train_acc"] for r in h], line=dict(color=c), showlegend=False, legendgroup=m, row=1, col=2)
        fig.add_scatter(x=ep, y=[r["val_acc"] for r in h], line=dict(color=c, dash="dash"), showlegend=False, legendgroup=m, row=1, col=2)
    fig.update_xaxes(title_text="Epoch")
    fig.update_layout(**NEUTRAL_LAYOUT, height=380, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    return fig


def reliability_fig(rel_by_model: dict):
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color="grey"), name="perfect"))
    for i, (m, r) in enumerate(rel_by_model.items()):
        fig.add_scatter(x=r["confidence"], y=r["accuracy"], mode="lines+markers", name=_label(m), line=dict(color=PALETTE[i % 7]))
    fig.update_layout(**NEUTRAL_LAYOUT, title="Reliability diagram", xaxis_title="Confidence", yaxis_title="Accuracy", height=380,
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def metric_bars_fig(rows: list[dict], keys=("accuracy", "recall", "specificity", "f1", "roc_auc")):
    fig = go.Figure()
    for i, k in enumerate(keys):
        fig.add_bar(name=k.replace("recall", "sensitivity"), x=[_label(r["model"]) for r in rows], y=[r[k] for r in rows],
                    marker_color=[ACCENT, "#4b5563", "#6b7280", "#9ca3af", "#c9ced6"][i % 5],
                    error_y=dict(type="data", symmetric=False,
                                 array=[(r["ci95"][k][1] - r[k]) if k in r.get("ci95", {}) else 0 for r in rows],
                                 arrayminus=[(r[k] - r["ci95"][k][0]) if k in r.get("ci95", {}) else 0 for r in rows]))
    fig.update_layout(**NEUTRAL_LAYOUT, barmode="group", yaxis=dict(range=[0, 1.02], title="score (95% bootstrap CI)"), height=400,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.2))
    return fig


def prob_bar_fig(probs: dict, pred: str):
    names = list(probs)
    fig = go.Figure(go.Bar(x=[probs[n] for n in names], y=names, orientation="h",
                           marker_color=[ACCENT if n == pred else "#c9ced6" for n in names],
                           text=[f"{probs[n]:.1%}" for n in names], textposition="auto"))
    fig.update_layout(**NEUTRAL_LAYOUT, xaxis=dict(range=[0, 1], title="Probability"), yaxis_autorange="reversed",
                      height=60 + 50 * len(names), margin=dict(l=10, r=10, t=10, b=10))
    return fig
