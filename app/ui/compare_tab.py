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
    """Renders the 32-bit vs 8-bit comparison tab."""
    st.subheader("32-bit vs 8-bit")
    st.info(_compute_fp32_vs_int8_summary(registry))

    st.markdown(
        "**How to read this:** Normal AI models store weights as **32-bit (FP32)** decimal numbers (4 bytes each). "
        "**8-bit (INT8)** rounds those weights into compact whole numbers (1 byte each), which cuts disk size by more than half "
        "and lets a normal CPU run math faster with almost the same accuracy."
    )

    # 6 ONNX models sorted by family, with best value marked in each column
    onnx_models = sorted(
        [m for m in registry if "onnx" in m["name"]],
        key=lambda m: (m["family"], 0 if m["precision"] == "FP32" else 1),
    )

    if onnx_models:
        best_acc = max(m["accuracy"] for m in onnx_models)
        best_size = min(m["size_mb"] for m in onnx_models)
        best_p50 = min(m["latency_ms"]["bs1"]["p50"] for m in onnx_models)

        onnx_table_rows = []
        onnx_chart_rows = []
        for m in onnx_models:
            prec = "8-bit (INT8)" if m["precision"] == "INT8" else "32-bit (FP32)"
            acc_pct = m["accuracy"] * 100.0
            size_mb = m["size_mb"]
            p50_ms = m["latency_ms"]["bs1"]["p50"]

            acc_str = f"{acc_pct:.2f}% (Best)" if m["accuracy"] == best_acc else f"{acc_pct:.2f}%"
            size_str = f"{size_mb:.1f} MB (Best)" if size_mb == best_size else f"{size_mb:.1f} MB"
            p50_str = f"{p50_ms:.1f} ms (Best)" if p50_ms == best_p50 else f"{p50_ms:.1f} ms"

            onnx_table_rows.append({
                "Model": m["family"],
                "Precision": prec,
                "Accuracy": acc_str,
                "Size": size_str,
                "Time per question": p50_str,
            })
            onnx_chart_rows.append({
                "Family": m["family"],
                "Precision": prec,
                "Accuracy (%)": round(acc_pct, 2),
                "Size (MB)": round(size_mb, 1),
                "Time per question (ms)": round(p50_ms, 1),
            })

        st.dataframe(pd.DataFrame(onnx_table_rows), width="stretch", hide_index=True)

        # Interactive Number Size demo
        families = sorted({m["family"] for m in onnx_models})
        st.markdown("#### Interactive number size demo")
        d1, d2 = st.columns([2, 2])
        with d1:
            demo_family = st.selectbox("Model family", families, key="cmp_demo_family")
        with d2:
            demo_precision = st.select_slider(
                "Number size",
                options=["32-bit (FP32)", "8-bit (INT8)"],
                value="8-bit (INT8)",
                key="cmp_number_size_slider",
            )

        fam_fp32 = next((m for m in onnx_models if m["family"] == demo_family and m["precision"] == "FP32"), None)
        fam_int8 = next((m for m in onnx_models if m["family"] == demo_family and m["precision"] == "INT8"), None)
        active_m = fam_int8 if demo_precision == "8-bit (INT8)" else fam_fp32
        if fam_fp32 and fam_int8 and active_m:
            max_size = max(fam_fp32["size_mb"], fam_int8["size_mb"], 1.0)
            max_lat = max(fam_fp32["latency_ms"]["bs1"]["p50"], fam_int8["latency_ms"]["bs1"]["p50"], 1.0)
            cur_size = active_m["size_mb"]
            cur_lat = active_m["latency_ms"]["bs1"]["p50"]
            cur_acc = active_m["accuracy"] * 100.0
            size_pct = (cur_size / max_size) * 100.0
            lat_pct = (cur_lat / max_lat) * 100.0
            bar_cls = "cmp-bar-int8" if demo_precision == "8-bit (INT8)" else "cmp-bar-fp32"

            st.markdown(
                f"""
                <div class="card-secondary">
                    <div class="card-title">{active_m['display_name']} — {demo_precision}</div>
                    <p class="card-text">
                        Accuracy: <strong>{cur_acc:.2f}%</strong> |
                        Size: <strong>{cur_size:.1f} MB</strong> |
                        Time per question: <strong>{cur_lat:.1f} ms</strong>
                    </p>
                    <div class="cmp-bar-label"><span>Disk size vs 32-bit</span><span>{cur_size:.1f} MB ({size_pct:.0f}%)</span></div>
                    <div class="cmp-bar-track"><div class="{bar_cls}" style="--target-width: {size_pct:.1f}%;"></div></div>
                    <div class="cmp-bar-label"><span>Time per question vs 32-bit</span><span>{cur_lat:.1f} ms ({lat_pct:.0f}%)</span></div>
                    <div class="cmp-bar-track"><div class="{bar_cls}" style="--target-width: {lat_pct:.1f}%;"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            morph_pct = st.slider(
                "Before (32-bit) to After (8-bit) morph (%)",
                min_value=0,
                max_value=100,
                value=100,
                step=10,
                key="cmp_morph_slider",
            )
            t = morph_pct / 100.0
            morph_size = fam_fp32["size_mb"] + (fam_int8["size_mb"] - fam_fp32["size_mb"]) * t
            morph_lat = fam_fp32["latency_ms"]["bs1"]["p50"] + (
                fam_int8["latency_ms"]["bs1"]["p50"] - fam_fp32["latency_ms"]["bs1"]["p50"]
            ) * t
            morph_size_w = (morph_size / max_size) * 100.0
            morph_lat_w = (morph_lat / max_lat) * 100.0
            st.markdown(
                f"""
                <div class="card-secondary">
                    <div class="cmp-bar-label"><span>Morph size ({morph_pct}% toward 8-bit)</span><span>{morph_size:.1f} MB</span></div>
                    <div class="cmp-bar-track"><div class="cmp-bar-int8" style="--target-width: {morph_size_w:.1f}%; transition: width 0.25s ease-out;"></div></div>
                    <div class="cmp-bar-label"><span>Morph speed ({morph_pct}% toward 8-bit)</span><span>{morph_lat:.1f} ms</span></div>
                    <div class="cmp-bar-track"><div class="cmp-bar-int8" style="--target-width: {morph_lat_w:.1f}%; transition: width 0.25s ease-out;"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Grouped bar chart", expanded=True):
            df_onnx = pd.DataFrame(onnx_chart_rows)
            metric_label = st.radio(
                "Compare:",
                ["Size", "Speed", "Accuracy"],
                horizontal=True,
                key="cmp_metric_radio",
            )
            col_map = {
                "Size": "Size (MB)",
                "Speed": "Time per question (ms)",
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
                transition={"duration": 600, "easing": "cubic-out"},
            )
            st.plotly_chart(fig, width="stretch")

    all_rows = [
        {
            "Model": m["display_name"],
            "Precision": "8-bit (INT8)" if m["precision"] == "INT8" else "32-bit (FP32)",
            "Accuracy (%)": round(m["accuracy"] * 100, 2),
            "Size (MB)": round(m["size_mb"], 1),
            "Time per question (ms)": round(m["latency_ms"]["bs1"]["p50"], 1),
            "Throughput (smp/s)": round(m["throughput"]["bs1"], 1),
        }
        for m in registry
    ]
    with st.expander("Full results table (all 9 versions)", expanded=False):
        st.dataframe(pd.DataFrame(all_rows), width="stretch", hide_index=True)

    with st.expander("More charts", expanded=False):
        render_charts_tab(registry)
