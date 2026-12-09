"""Interactive Pareto trade-off chart tab."""

from typing import Dict, Any, List
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from selector.pareto import compute_pareto_frontier


def render_charts_tab(registry: List[Dict[str, Any]]) -> None:
    """Renders Accuracy vs p95 Latency scatter plot with Pareto frontier highlighted."""
    st.subheader("Accuracy vs Tail Latency (p95) Trade-Off")
    st.write(
        "Models on the teal Pareto line offer the best trade-off: no other model is both more accurate and faster/smaller."
    )

    frontier = compute_pareto_frontier(registry)
    pareto_names = {m["name"] for m in frontier}

    df = pd.DataFrame([
        {
            "name": m["name"],
            "display_name": m["display_name"],
            "accuracy_pct": round(m["accuracy"] * 100, 2),
            "p95_ms": round(m["latency_ms"]["bs1"]["p95"], 2),
            "p50_ms": round(m["latency_ms"]["bs1"]["p50"], 2),
            "size_mb": round(m["size_mb"], 2),
            "throughput": round(m["throughput"]["bs1"], 2),
            "precision": "8-bit (INT8)" if m["precision"] == "INT8" else "32-bit (FP32)",
            "is_pareto": m["name"] in pareto_names,
        }
        for m in registry
    ])

    fig = go.Figure()

    non_pareto = df[~df["is_pareto"]]
    pareto_df = df[df["is_pareto"]].sort_values("p95_ms")

    fig.add_trace(
        go.Scatter(
            x=non_pareto["p95_ms"],
            y=non_pareto["accuracy_pct"],
            mode="markers",
            name="Other Models",
            marker=dict(
                size=non_pareto["size_mb"] / 12 + 8,
                color="#64748B",
                opacity=0.8,
                line=dict(width=1, color="#CBD5E1"),
            ),
            text=non_pareto["display_name"],
            customdata=non_pareto[["size_mb", "p50_ms", "throughput", "precision"]],
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Precision: %{customdata[3]}<br>"
                "Accuracy: %{y:.2f}%<br>"
                "p95 Latency: %{x:.2f} ms<br>"
                "p50 Latency: %{customdata[1]:.2f} ms<br>"
                "Size: %{customdata[0]:.1f} MB<br>"
                "Throughput: %{customdata[2]:.1f} smp/s<extra></extra>"
            ),
        )
    )

    # Pareto frontier line + highlighted markers
    fig.add_trace(
        go.Scatter(
            x=pareto_df["p95_ms"],
            y=pareto_df["accuracy_pct"],
            mode="lines+markers+text",
            name="Pareto Frontier (Best Trade-Off)",
            line=dict(color="#2DD4BF", width=2, dash="dash"),
            marker=dict(
                size=pareto_df["size_mb"] / 12 + 10,
                color="#2DD4BF",
                line=dict(width=2, color="#F8FAFC"),
            ),
            text=pareto_df["display_name"].str.replace(" (ONNX INT8)", " INT8", regex=False).str.replace(" (ONNX FP32)", " ONNX FP32", regex=False).str.replace(" (PyTorch FP32)", " PT FP32", regex=False),
            textposition="top right",
            textfont=dict(size=11, color="#F8FAFC"),
            customdata=pareto_df[["size_mb", "p50_ms", "throughput", "precision"]],
            hovertemplate=(
                "<b>%{text} (Pareto Optimal)</b><br>"
                "Precision: %{customdata[3]}<br>"
                "Accuracy: %{y:.2f}%<br>"
                "p95 Latency: %{x:.2f} ms<br>"
                "p50 Latency: %{customdata[1]:.2f} ms<br>"
                "Size: %{customdata[0]:.1f} MB<br>"
                "Throughput: %{customdata[2]:.1f} smp/s<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#1E293B",
        xaxis_title="Tail Latency p95 (ms, lower is better)",
        yaxis_title="Banking77 Test Accuracy (%, higher is better)",
        font=dict(color="#F8FAFC"),
        height=520,
        margin=dict(l=40, r=40, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Scatter plot of Banking77 accuracy (%) vs p95 CPU latency (ms). Bubble size reflects disk size in MB, and teal points highlight Pareto-optimal models."
    )
