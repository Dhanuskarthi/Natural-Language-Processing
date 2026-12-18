"""32-bit (FP32) vs 8-bit (INT8) comparison tab."""

from typing import Dict, Any, List
import pandas as pd
import plotly.express as px
import streamlit as st
from app.ui.charts_tab import render_charts_tab


def _compute_fp32_vs_int8_summary(registry: List[Dict[str, Any]]) -> str:
    """Computes size reduction, speedup, and max accuracy drop dynamically from registry.json."""
    onnx_fp32 = {m["family"]: m for m in registry if "onnx_fp32" in m["name"]}
    onnx_int8 = {m["family"]: m for m in registry if "onnx_int8" in m["name"]}

    size_reductions = []
    speedups = []
    acc_drops = []

    for fam, fp32_m in onnx_fp32.items():
        int8_m = onnx_int8.get(fam)
        if not int8_m:
            continue
        size_reductions.append((1.0 - int8_m["size_mb"] / max(fp32_m["size_mb"], 0.01)) * 100.0)
        speedups.append(fp32_m["latency_ms"]["bs1"]["p50"] / max(int8_m["latency_ms"]["bs1"]["p50"], 0.01))
        acc_drops.append((fp32_m["accuracy"] - int8_m["accuracy"]) * 100.0)

    if not size_reductions:
        return "8-bit models are smaller and faster than 32-bit models with minimal accuracy loss."

    avg_size_red = sum(size_reductions) / len(size_reductions)
    avg_speedup = sum(speedups) / len(speedups)
    max_drop = max(0.0, max(acc_drops))
    return (
        f"On average, 8-bit ONNX models are {avg_size_red:.0f}% smaller and about {avg_speedup:.1f}x faster "
        f"than 32-bit ONNX models, and lose less than {max_drop:.1f} points of accuracy."
    )


def render_compare_tab(registry: List[Dict[str, Any]]) -> None:
    """Renders the simplified 32-bit vs 8-bit comparison tab."""
    st.subheader("32-bit vs 8-bit")
    st.info(_compute_fp32_vs_int8_summary(registry))

    rows = []
    onnx_rows = []
    for m in registry:
        prec_label = "8-bit (INT8)" if m["precision"] == "INT8" else "32-bit (FP32)"
        runtime = "ONNX" if "onnx" in m["name"] else "PyTorch"
        row = {
            "Model": m["display_name"],
            "Family": m["family"],
            "Runtime": runtime,
            "Precision": prec_label,
            "Accuracy (%)": round(m["accuracy"] * 100, 2),
            "Size (MB)": round(m["size_mb"], 1),
            "Speed (p50 ms)": round(m["latency_ms"]["bs1"]["p50"], 1),
            "Throughput (smp/s)": round(m["throughput"]["bs1"], 1),
        }
        rows.append(row)
        if runtime == "ONNX":
            onnx_rows.append(row)

    df_onnx = pd.DataFrame(onnx_rows)

    metric_label = st.radio(
        "Compare:",
        ["Size", "Speed", "Accuracy"],
        horizontal=True,
        key="cmp_metric_radio",
    )
    col_map = {
        "Size": "Size (MB)",
        "Speed": "Speed (p50 ms)",
        "Accuracy": "Accuracy (%)",
    }
    y_col = col_map[metric_label]

    fig = px.bar(
        df_onnx,
        x="Family",
        y=y_col,
        color="Precision",
        barmode="group",
        text_auto=".1f",
        color_discrete_map={
            "32-bit (FP32)": "#64748B",
            "8-bit (INT8)": "#2DD4BF",
        },
        template="plotly_dark",
        title=f"ONNX 32-bit (FP32) vs 8-bit (INT8): {y_col}",
    )
    fig.update_layout(
        paper_bgcolor="#0F172A",
        plot_bgcolor="#1E293B",
        font=dict(color="#F8FAFC"),
        legend_title_text="Precision",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("Full results table", expanded=False):
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("More charts", expanded=False):
        render_charts_tab(registry)
