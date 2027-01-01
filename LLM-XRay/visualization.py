"""Plotly charts and HTML workflow diagrams for LLM X-Ray."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import plotly.graph_objects as go

TOKEN_COLORS = [
    "#DBEAFE",  # blue-100
    "#EDE9FE",  # violet-100
    "#CCFBF1",  # teal-100
    "#FEF3C7",  # amber-100
    "#FCE7F3",  # pink-100
    "#DCFCE7",  # green-100
    "#E0E7FF",  # indigo-100
    "#FFEDD5",  # orange-100
]
TOKEN_BORDERS = [
    "#3B82F6",
    "#8B5CF6",
    "#14B8A6",
    "#F59E0B",
    "#EC4899",
    "#22C55E",
    "#6366F1",
    "#F97316",
]


def _base_layout(title: str = "", height: int = 430) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 15}},
        "height": height,
        "margin": {"l": 48, "r": 24, "t": 50, "b": 48},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(248,250,252,0.7)",
        "font": {"family": "Inter, Segoe UI, sans-serif", "size": 12},
    }


def render_pipeline_html(active_stage: str | None = None) -> str:
    """Render the PRD core inference flow bar."""
    stages = [
        "Input",
        "Tokenization",
        "Token IDs",
        "Embeddings",
        "Transformer Layers",
        "Attention",
        "Hidden States",
        "Logits",
        "Probabilities",
        "Next Token",
        "Response",
    ]
    items = []
    for i, stage in enumerate(stages):
        is_active = active_stage is not None and stage.lower() == active_stage.lower()
        bg = "#2563EB" if is_active else "#EEF2FF"
        fg = "#FFFFFF" if is_active else "#1E293B"
        border = "#1D4ED8" if is_active else "#CBD5E1"
        items.append(
            f'<span style="display:inline-block;padding:5px 10px;margin:2px;border-radius:999px;'
            f'background:{bg};color:{fg};border:1px solid {border};font-size:12px;font-weight:600;">'
            f'{html.escape(stage)}</span>'
        )
        if i < len(stages) - 1:
            items.append('<span style="color:#64748B;font-weight:700;margin:0 2px;">→</span>')
    return (
        '<div style="padding:10px 12px;border-radius:12px;background:#F8FAFC;'
        'border:1px solid #E2E8F0;line-height:2.1;text-align:center;">'
        + "".join(items)
        + "</div>"
    )


def render_token_chips_html(rows: list[dict[str, Any]]) -> str:
    """Render colored token chips showing readable token text and IDs."""
    chips = []
    for i, row in enumerate(rows):
        bg = TOKEN_COLORS[i % len(TOKEN_COLORS)]
        border = TOKEN_BORDERS[i % len(TOKEN_BORDERS)]
        label = html.escape(str(row["Display"]))
        tid = row["Token ID"]
        pos = row["Position"]
        chips.append(
            f'<div style="display:inline-flex;flex-direction:column;align-items:center;'
            f'margin:4px;padding:6px 10px;border-radius:10px;background:{bg};'
            f'border:1.5px solid {border};min-width:52px;">'
            f'<span style="font-size:14px;font-weight:700;color:#0F172A;font-family:monospace;">{label}</span>'
            f'<span style="font-size:10px;color:#475569;margin-top:2px;">#{pos} · ID {tid}</span>'
            f'</div>'
        )
    return '<div style="display:flex;flex-wrap:wrap;gap:2px;padding:8px 0;">' + "".join(chips) + "</div>"


def render_architecture_html(
    num_layers: int,
    selected_layer: int,
    hidden_size: int,
    num_heads: int,
) -> str:
    """Render the vertical Transformer architecture flow highlighting the active layer."""
    blocks = []

    def _box(label: str, sub: str, bg: str, border: str, fg: str = "#0F172A", bold: bool = False) -> str:
        weight = "700" if bold else "600"
        return (
            f'<div style="padding:7px 14px;border-radius:8px;background:{bg};border:1.5px solid {border};'
            f'color:{fg};text-align:center;font-size:12.5px;font-weight:{weight};width:100%;box-sizing:border-box;">'
            f'{html.escape(label)}'
            f'<div style="font-size:10.5px;font-weight:400;opacity:0.85;">{html.escape(sub)}</div>'
            f'</div>'
        )

    arrow = '<div style="text-align:center;color:#64748B;font-size:13px;line-height:1.1;margin:2px 0;">↓</div>'

    blocks.append(_box("Input Embeddings", f"vocab → {hidden_size} dims", "#ECFDF5", "#10B981"))
    blocks.append(arrow)

    # Show layers compactly while always showing 1, 2, selected, and last layer
    shown = sorted({1, 2, max(1, selected_layer - 1), selected_layer, min(num_layers, selected_layer + 1), num_layers})
    prev = 0
    for layer in shown:
        if prev > 0 and layer > prev + 1:
            blocks.append(
                f'<div style="text-align:center;color:#64748B;font-size:12px;margin:2px 0;">'
                f'⋮ ({layer - prev - 1} more Transformer layers)</div>'
            )
            blocks.append(arrow)
        if layer == selected_layer:
            blocks.append(
                _box(
                    f"★ Layer {layer} (Selected)",
                    f"RMSNorm → {num_heads}-Head Self-Attention → SwiGLU MLP",
                    "#2563EB",
                    "#1D4ED8",
                    "#FFFFFF",
                    bold=True,
                )
            )
        else:
            blocks.append(
                _box(
                    f"Layer {layer}",
                    f"Self-Attention ({num_heads} heads) + MLP",
                    "#F1F5F9",
                    "#CBD5E1",
                )
            )
        blocks.append(arrow)
        prev = layer

    blocks.append(_box("Final RMSNorm + LM Head", f"{hidden_size} → vocab logits", "#FEF3C7", "#F59E0B"))
    blocks.append(arrow)
    blocks.append(_box("Output Probabilities", "Softmax → Next Token", "#EDE9FE", "#8B5CF6"))

    return '<div style="max-width:340px;margin:0 auto;">' + "".join(blocks) + "</div>"


def plot_embedding_pca(
    coords: np.ndarray,
    token_labels: list[str],
    variance_ratios: list[float],
    title: str = "2D PCA Projection of Token Embeddings",
) -> go.Figure:
    """Create a 2D PCA scatter plot of input token embeddings."""
    fig = go.Figure()
    n = len(token_labels)
    colors = list(range(n))

    fig.add_trace(
        go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers+text",
            text=token_labels,
            textposition="top center",
            textfont={"size": 12, "color": "#0F172A"},
            marker={
                "size": 14,
                "color": colors,
                "colorscale": "Viridis",
                "line": {"width": 1.5, "color": "#FFFFFF"},
            },
            customdata=list(zip(range(n), token_labels)),
            hovertemplate="<b>Token:</b> %{customdata[1]}<br>"
                          "<b>Position:</b> %{customdata[0]}<br>"
                          "<b>PC1:</b> %{x:.3f}<br>"
                          "<b>PC2:</b> %{y:.3f}<extra></extra>",
        )
    )

    layout = _base_layout(title=title, height=430)
    layout["xaxis"] = {"title": f"PC1 ({variance_ratios[0]:.1f}% variance)", "zeroline": True, "zerolinecolor": "#CBD5E1"}
    layout["yaxis"] = {"title": f"PC2 ({variance_ratios[1]:.1f}% variance)", "zeroline": True, "zerolinecolor": "#CBD5E1"}
    fig.update_layout(**layout)
    return fig


def plot_embedding_vector_heatmap(
    embeddings: np.ndarray,
    token_labels: list[str],
    max_dims: int = 64,
) -> go.Figure:
    """Show first N embedding dimensions across all prompt tokens as a heatmap."""
    slice_arr = embeddings[:, :max_dims]
    fig = go.Figure(
        data=go.Heatmap(
            z=slice_arr,
            x=[f"d{i}" for i in range(slice_arr.shape[1])],
            y=token_labels,
            colorscale="RdBu",
            zmid=0.0,
            colorbar={"title": "Value"},
            hovertemplate="Token: %{y}<br>Dim: %{x}<br>Value: %{z:.4f}<extra></extra>",
        )
    )
    layout = _base_layout(
        title=f"Embedding Values Heatmap (first {slice_arr.shape[1]} of {embeddings.shape[1]} dims)",
        height=max(260, min(520, 120 + 28 * len(token_labels))),
    )
    layout["yaxis"] = {"autorange": "reversed"}
    layout["xaxis"] = {"title": "Embedding Dimension"}
    fig.update_layout(**layout)
    return fig


def plot_attention_heatmap(
    attn_matrix: np.ndarray,
    token_labels: list[str],
    layer_num: int,
    head_label: str,
) -> go.Figure:
    """Plot a causal attention weight matrix as an interactive Plotly heatmap."""
    pct_matrix = attn_matrix * 100.0
    show_text = len(token_labels) <= 14
    text_vals = [[f"{val:.0f}%" if val >= 0.5 else "" for val in row] for row in pct_matrix] if show_text else None

    fig = go.Figure(
        data=go.Heatmap(
            z=pct_matrix,
            x=token_labels,
            y=token_labels,
            colorscale="Blues",
            zmin=0,
            zmax=float(max(10.0, np.max(pct_matrix))),
            text=text_vals,
            texttemplate="%{text}" if show_text else None,
            textfont={"size": 10},
            colorbar={"title": "Weight (%)"},
            hovertemplate="<b>Query (from):</b> %{y}<br>"
                          "<b>Key (attends to):</b> %{x}<br>"
                          "<b>Attention:</b> %{z:.2f}%<extra></extra>",
        )
    )
    size_h = max(380, min(640, 150 + 36 * len(token_labels)))
    layout = _base_layout(
        title=f"Attention Weights — Layer {layer_num}, {head_label}",
        height=size_h,
    )
    layout["xaxis"] = {"title": "Key Token (attended TO)", "side": "top", "tickangle": -35}
    layout["yaxis"] = {"title": "Query Token (attending FROM)", "autorange": "reversed"}
    fig.update_layout(**layout)
    return fig


def plot_hidden_states_pca(
    coords: np.ndarray,
    token_labels: list[str],
    variance_ratios: list[float],
    layer_name: str,
) -> go.Figure:
    """Plot 2D PCA projection of hidden states at a selected Transformer layer."""
    return plot_embedding_pca(
        coords=coords,
        token_labels=token_labels,
        variance_ratios=variance_ratios,
        title=f"Hidden States 2D PCA — {layer_name}",
    )


def plot_layer_norms(layer_stats: list[dict[str, Any]], selected_layer: int) -> go.Figure:
    """Plot mean L2 norm progression from Embeddings through Layer 28."""
    labels = [s["label"] for s in layer_stats]
    norms = [s["mean_l2_norm"] for s in layer_stats]
    indices = [s["layer_idx"] for s in layer_stats]

    colors = ["#2563EB" if idx == selected_layer else "#94A3B8" for idx in indices]
    sizes = [12 if idx == selected_layer else 7 for idx in indices]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=norms,
            mode="lines+markers",
            line={"color": "#4F46E5", "width": 2.5},
            marker={"color": colors, "size": sizes, "line": {"color": "#FFFFFF", "width": 1}},
            hovertemplate="<b>%{x}</b><br>Mean L2 Norm: %{y:.2f}<extra></extra>",
        )
    )

    layout = _base_layout(title="Mean Hidden-State L2 Norm Across All Layers", height=320)
    layout["xaxis"] = {"tickangle": -45}
    layout["yaxis"] = {"title": "Mean L2 Norm"}
    fig.update_layout(**layout)
    return fig


def plot_logits_bar_chart(
    top_predictions: list[dict[str, Any]],
    value_mode: str = "probability",
    title: str = "Top Next-Token Predictions",
) -> go.Figure:
    """Horizontal bar chart for top predicted tokens (probabilities or raw logits)."""
    ordered = list(reversed(top_predictions))
    labels = [f"{p['label']}  (ID {p['token_id']})" for p in ordered]

    if value_mode == "logit":
        values = [p["logit"] for p in ordered]
        text_labels = [f"{v:.2f}" for v in values]
        x_title = "Raw Logit Score"
        hover = "<b>Token:</b> %{y}<br><b>Logit:</b> %{x:.4f}<extra></extra>"
        color = "#7C3AED"
    else:
        values = [p["probability"] * 100.0 for p in ordered]
        text_labels = [f"{v:.2f}%" for v in values]
        x_title = "Probability (%)"
        hover = "<b>Token:</b> %{y}<br><b>Probability:</b> %{x:.2f}%<extra></extra>"
        color = "#2563EB"

    fig = go.Figure(
        data=go.Bar(
            x=values,
            y=labels,
            orientation="h",
            text=text_labels,
            textposition="outside",
            marker={"color": color, "opacity": 0.9},
            hovertemplate=hover,
        )
    )
    layout = _base_layout(title=title, height=max(320, 42 * len(ordered) + 80))
    layout["xaxis"] = {"title": x_title}
    layout["margin"]["l"] = 140
    layout["margin"]["r"] = 60
    fig.update_layout(**layout)
    return fig


def plot_step_candidates(step_info: dict[str, Any]) -> go.Figure:
    """Plot Top-5 competing candidate tokens at a specific autoregressive step."""
    cands = list(reversed(step_info["top_candidates"]))
    labels = [f"{c['label']} (ID {c['token_id']})" for c in cands]
    probs = [c["probability"] * 100.0 for c in cands]
    colors = ["#0D9488" if c["chosen"] else "#CBD5E1" for c in cands]
    text_vals = [
        f"{p:.1f}% ★ CHOSEN" if c["chosen"] else f"{p:.1f}%"
        for c, p in zip(cands, probs)
    ]

    fig = go.Figure(
        data=go.Bar(
            x=probs,
            y=labels,
            orientation="h",
            text=text_vals,
            textposition="outside",
            marker={"color": colors},
            hovertemplate="<b>Candidate:</b> %{y}<br><b>Probability:</b> %{x:.2f}%<extra></extra>",
        )
    )
    layout = _base_layout(
        title=f"Step {step_info['step']} — Competing Candidates (Chosen: {step_info['label']})",
        height=300,
    )
    layout["xaxis"] = {"title": "Probability (%)", "range": [0, max(105.0, max(probs) * 1.35)]}
    layout["margin"]["l"] = 140
    layout["margin"]["r"] = 95
    fig.update_layout(**layout)
    return fig
