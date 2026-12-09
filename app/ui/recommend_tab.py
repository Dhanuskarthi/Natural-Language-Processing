"""Recommend tab: natural language routing, constraint chips, and ranked model cards."""

from typing import Dict, Any, List
import streamlit as st
from selector.route import select


def _find_closest_model(registry: List[Dict[str, Any]], constraints: Dict[str, Any]) -> Dict[str, Any]:
    """Finds the closest model when no candidate meets all constraints."""
    max_lat = constraints.get("max_latency_ms")
    max_mem = constraints.get("max_memory_mb")

    def violation_score(m: Dict[str, Any]) -> float:
        score = 0.0
        lat = m["latency_ms"]["bs1"]["p95"]
        size = m["size_mb"]
        if max_lat is not None and lat > max_lat:
            score += (lat - max_lat) / max(max_lat, 1.0)
        if max_mem is not None and size > max_mem:
            score += (size - max_mem) / max(max_mem, 1.0)
        return score

    return min(registry, key=violation_score)


def render_recommend_tab(
    active_query: str,
    preset_choice: str,
    registry: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Renders the Recommend tab and returns the selector results."""
    results = select(active_query, preset=preset_choice)

    task_label = results["detected_task"].replace("_", " ").title()
    task_conf = f"{results['task_confidence'] * 100:.0f}%"
    hw_label = results["constraints"].get("hardware") or "Any"
    lat_val = results["constraints"].get("max_latency_ms")
    mem_val = results["constraints"].get("max_memory_mb")
    lat_label = f"<= {lat_val:.0f} ms" if lat_val is not None else "No limit"
    mem_label = f"<= {mem_val:.0f} MB" if mem_val is not None else "No limit"

    st.markdown(
        f"""
        <div class="chip-row" aria-label="Detected task and constraints">
            <span class="chip">Task: <strong>{task_label}</strong> ({task_conf})</span>
            <span class="chip">Hardware: <strong>{hw_label}</strong></span>
            <span class="chip">Max Latency (p95): <strong>{lat_label}</strong></span>
            <span class="chip">Max Size: <strong>{mem_label}</strong></span>
            <span class="chip">Goal: <strong>{preset_choice.replace('_', ' ').title()}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if results["status"] == "no_fit":
        st.error("No model fits all of your limits.")
        if registry:
            closest = _find_closest_model(registry, results["constraints"])
            c_lat = closest["latency_ms"]["bs1"]["p95"]
            c_size = closest["size_mb"]
            c_acc = closest["accuracy"] * 100
            reasons = []
            if lat_val is not None and c_lat > lat_val:
                reasons.append(f"its p95 latency is {c_lat:.2f} ms (limit: {lat_val:.0f} ms)")
            if mem_val is not None and c_size > mem_val:
                reasons.append(f"its size is {c_size:.1f} MB (limit: {mem_val:.0f} MB)")
            reason_text = " and ".join(reasons) if reasons else "of your hardware filter"

            st.markdown(
                f"""
                <div class="card-secondary">
                    <div class="card-title">Closest Available Model: {closest['display_name']}</div>
                    <p class="card-text">
                        Accuracy: <strong>{c_acc:.2f}%</strong> | p95 Latency: <strong>{c_lat:.2f} ms</strong> | Size: <strong>{c_size:.1f} MB</strong>
                    </p>
                    <p class="card-reason">Why it missed: {reason_text}. Try relaxing your limit slightly in the sidebar.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return results

    top_models = results["top_models"]
    if not top_models:
        return results

    # Top 1: Large featured card
    m1 = top_models[0]
    prec1 = "8-bit (INT8)" if m1["precision"] == "INT8" else "32-bit (FP32)"
    pareto1 = "Pareto Optimal" if m1.get("is_pareto") else "Valid Match"

    st.markdown(
        f"""
        <div class="card-featured">
            <div class="badge-row">
                <span class="badge-teal">#1 Best Match</span>
                <span class="badge-muted">{prec1}</span>
                <span class="badge-muted">{pareto1}</span>
            </div>
            <h3 class="card-title-lg">{m1['display_name']}</h3>
            <p class="card-reason">{m1['explanation']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test Accuracy", f"{m1['accuracy'] * 100:.2f}%")
    c2.metric("Median Latency (p50)", f"{m1['latency_ms']['bs1']['p50']:.2f} ms")
    c3.metric("Tail Latency (p95)", f"{m1['latency_ms']['bs1']['p95']:.2f} ms")
    c4.metric("Disk Size", f"{m1['size_mb']:.1f} MB")

    # Next 2: Smaller side-by-side cards
    if len(top_models) > 1:
        st.markdown("#### Other Good Options")
        cols = st.columns(len(top_models) - 1)
        for col, m in zip(cols, top_models[1:]):
            prec = "8-bit (INT8)" if m["precision"] == "INT8" else "32-bit (FP32)"
            with col:
                st.markdown(
                    f"""
                    <div class="card-secondary">
                        <div class="badge-row">
                            <span class="badge-muted">#{m['rank']}</span>
                            <span class="badge-muted">{prec}</span>
                        </div>
                        <div class="card-title">{m['display_name']}</div>
                        <p class="card-text">
                            Acc: <strong>{m['accuracy']*100:.2f}%</strong> |
                            p50: <strong>{m['latency_ms']['bs1']['p50']:.1f} ms</strong> |
                            p95: <strong>{m['latency_ms']['bs1']['p95']:.1f} ms</strong> |
                            Size: <strong>{m['size_mb']:.1f} MB</strong>
                        </p>
                        <p class="card-reason">{m['explanation']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    return results
