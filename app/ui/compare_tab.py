"""32-bit (FP32) vs 8-bit (INT8) comparison tab."""

from typing import Dict, Any, List
import pandas as pd
import plotly.express as px
import streamlit as st


def render_compare_tab(registry: List[Dict[str, Any]]) -> None:
    """Renders side-by-side 32-bit (FP32) vs 8-bit (INT8) tables and grouped bar charts."""
    st.subheader("32-bit (FP32) vs 8-bit (INT8) Comparison")
    st.write(
        "Every number below comes from our Banking77 test run (3,080 queries) and host CPU benchmarks (AMD Ryzen 3 7320U, batch size 1)."
    )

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
            "Size (MB)": round(m["size_mb"], 2),
            "p50 (ms)": round(m["latency_ms"]["bs1"]["p50"], 2),
            "p95 (ms)": round(m["latency_ms"]["bs1"]["p95"], 2),
            "Throughput (smp/s)": round(m["throughput"]["bs1"], 2),
        }
        rows.append(row)
        if runtime == "ONNX":
            onnx_rows.append(row)

    df_all = pd.DataFrame(rows)
    st.dataframe(df_all, use_container_width=True, hide_index=True)

    st.markdown("### ONNX 32-bit (FP32) vs 8-bit (INT8) Grouped Charts")
    df_onnx = pd.DataFrame(onnx_rows)

    metric_choice = st.radio(
        "Select metric to compare:",
        ["Size (MB)", "p50 (ms)", "p95 (ms)", "Accuracy (%)"],
        horizontal=True,
    )

    fig = px.bar(
        df_onnx,
        x="Family",
        y=metric_choice,
        color="Precision",
        barmode="group",
        text_auto=".2f",
        color_discrete_map={
            "32-bit (FP32)": "#64748B",
            "8-bit (INT8)": "#2DD4BF",
        },
        template="plotly_dark",
        title=f"ONNX 32-bit (FP32) vs 8-bit (INT8): {metric_choice}",
    )
    fig.update_layout(
        paper_bgcolor="#0F172A",
        plot_bgcolor="#1E293B",
        font=dict(color="#F8FAFC"),
        legend_title_text="Precision",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Grouped bar chart comparing ONNX 32-bit (FP32) and 8-bit (INT8) models on {metric_choice}."
    )

    st.info(
        "In simple words: converting weights from 32-bit numbers to 8-bit integers cuts model disk size by more than half "
        "and speeds up CPU inference 2x to 5x vs ONNX 32-bit (and up to 9.75x vs PyTorch 32-bit), while losing less than 0.65% accuracy."
    )
