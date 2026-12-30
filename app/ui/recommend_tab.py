"""Find a model tab: simple text box, on_click examples, More options expander, and Best match card."""

from typing import Dict, Any, List
import math
import streamlit as st
from selector.route import select


GOAL_LABELS = {
    "balanced": "Balanced",
    "fastest": "Fastest",
    "max_accuracy": "Most accurate",
    "edge": "Smallest",
}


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


def _set_example(query_text: str, goal_key: str) -> None:
    """on_click callback for example buttons."""
    st.session_state["find_query_input"] = query_text
    st.session_state["find_goal_select"] = goal_key
    st.session_state["find_hw_select"] = "Auto-detect"
    st.session_state["find_lat_on"] = False
    st.session_state["find_mem_on"] = False


def render_recommend_tab(registry: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Renders the Find a model tab and stores active_query in session_state."""
    if "find_query_input" not in st.session_state:
        st.session_state["find_query_input"] = "bank chatbot, CPU only, under 25 ms"
    if "find_goal_select" not in st.session_state:
        st.session_state["find_goal_select"] = "balanced"
    if "find_hw_select" not in st.session_state:
        st.session_state["find_hw_select"] = "Auto-detect"
    if "find_lat_on" not in st.session_state:
        st.session_state["find_lat_on"] = False
    if "find_lat_val" not in st.session_state:
        st.session_state["find_lat_val"] = 50
    if "find_mem_on" not in st.session_state:
        st.session_state["find_mem_on"] = False
    if "find_mem_val" not in st.session_state:
        st.session_state["find_mem_val"] = 250

    user_query = st.text_input(
        "What do you need? (example: bank chatbot, CPU only, under 25 ms)",
        key="find_query_input",
    )

    # 3 example buttons using on_click callbacks (no st.rerun)
    b1, b2, b3 = st.columns(3)
    b1.button(
        "Fast on a CPU",
        key="ex_fast_cpu",
        on_click=_set_example,
        args=("bank chatbot, CPU only, under 25 ms", "fastest"),
        width="stretch",
    )
    b2.button(
        "Small for a phone",
        key="ex_small_phone",
        on_click=_set_example,
        args=("mobile edge banking assistant under 130 mb", "edge"),
        width="stretch",
    )
    b3.button(
        "Most accurate",
        key="ex_most_accurate",
        on_click=_set_example,
        args=("bank chatbot on CPU server with max accuracy", "max_accuracy"),
        width="stretch",
    )

    with st.expander("More options", expanded=False):
        o1, o2 = st.columns(2)
        with o1:
            preset_choice = st.selectbox(
                "Goal",
                options=["balanced", "fastest", "max_accuracy", "edge"],
                format_func=lambda x: GOAL_LABELS[x],
                key="find_goal_select",
            )
            override_hw = st.selectbox(
                "Hardware",
                ["Auto-detect", "CPU", "Edge", "GPU"],
                key="find_hw_select",
            )
        with o2:
            enable_lat_cap = st.checkbox("Set max latency (ms)", key="find_lat_on")
            override_lat = st.slider(
                "Max latency (ms)", 5, 250, step=5, key="find_lat_val", disabled=not enable_lat_cap
            )
            enable_mem_cap = st.checkbox("Set max size (MB)", key="find_mem_on")
            override_mem = st.slider(
                "Max size (MB)", 50, 450, step=10, key="find_mem_val", disabled=not enable_mem_cap
            )

    active_query = user_query.strip()
    if not active_query:
        st.warning("Please type what you need above, or click one of the 3 example buttons.")
        st.session_state["active_query"] = ""
        return {"status": "empty", "top_models": []}

    if enable_lat_cap:
        active_query += f", under {override_lat} ms"
    if enable_mem_cap:
        active_query += f", memory < {override_mem} MB"
    if override_hw != "Auto-detect":
        active_query += f", {override_hw} only"

    st.session_state["active_query"] = active_query
    results = select(active_query, preset=preset_choice)

    task_label = results["detected_task"].replace("_", " ").capitalize()
    hw_label = results["constraints"].get("hardware") or "Any"
    lat_val = results["constraints"].get("max_latency_ms")
    mem_val = results["constraints"].get("max_memory_mb")

    limit_parts = []
    if lat_val is not None:
        limit_parts.append(f"under {lat_val:.0f} ms")
    if mem_val is not None:
        limit_parts.append(f"under {mem_val:.0f} MB")
    limits_text = ", ".join(limit_parts) if limit_parts else "no strict limits"

    st.caption(f"We understood: {task_label}, {hw_label} hardware, {limits_text} (Goal: {GOAL_LABELS[preset_choice]}).")

    if results["status"] == "no_fit":
        st.error("No model fits all of your limits.")
        if registry:
            closest = _find_closest_model(registry, results["constraints"])
            c_lat = closest["latency_ms"]["bs1"]["p95"]
            c_p50 = closest["latency_ms"]["bs1"]["p50"]
            c_size = closest["size_mb"]
            c_acc = closest["accuracy"] * 100

            relax_parts = []
            if lat_val is not None and c_lat > lat_val:
                relax_parts.append(f"raise latency limit to at least {math.ceil(c_lat)} ms (closest is {c_lat:.1f} ms)")
            if mem_val is not None and c_size > mem_val:
                relax_parts.append(f"raise size limit to at least {math.ceil(c_size)} MB (closest is {c_size:.1f} MB)")
            relax_text = " or ".join(relax_parts) if relax_parts else "relax your hardware filter"

            st.markdown(
                f"""
                <div class="card-secondary">
                    <div class="card-title">Closest model: {closest['display_name']}</div>
                    <p class="card-text">
                        Accuracy: <strong>{c_acc:.1f}%</strong> | Time per question: <strong>{c_p50:.1f} ms</strong> | Size: <strong>{c_size:.0f} MB</strong>
                    </p>
                    <p class="card-reason">To use it, {relax_text}.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return results

    top_models = results["top_models"]
    if not top_models:
        return results

    # One large Best match card with only 3 numbers
    m1 = top_models[0]
    prec1 = "8-bit (INT8)" if m1["precision"] == "INT8" else "32-bit (FP32)"
    st.markdown(
        f"""
        <div class="card-featured">
            <div class="badge-row">
                <span class="badge-teal">Best match</span>
                <span class="badge-muted">{prec1}</span>
            </div>
            <h3 class="card-title-lg">{m1['display_name']}</h3>
            <p class="card-reason">{m1['explanation']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    acc_val = f"{m1['accuracy'] * 100:.1f}%"
    lat_val = f"{m1['latency_ms']['bs1']['p50']:.1f} ms"
    size_val = f"{m1['size_mb']:.0f} MB"
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-box">
                <div class="kpi-label">Accuracy</div>
                <div class="kpi-value">{acc_val}</div>
            </div>
            <div class="kpi-box">
                <div class="kpi-label">Time per question</div>
                <div class="kpi-value">{lat_val}</div>
            </div>
            <div class="kpi-box">
                <div class="kpi-label">Size</div>
                <div class="kpi-value">{size_val}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Other 2 inside an expander
    if len(top_models) > 1:
        with st.expander("Other good options", expanded=False):
            for idx, m in enumerate(top_models[1:], start=1):
                prec = "8-bit (INT8)" if m["precision"] == "INT8" else "32-bit (FP32)"
                st.markdown(
                    f"""
                    <div class="card-secondary" style="--stagger-idx: {idx};">
                        <div class="badge-row">
                            <span class="badge-muted">#{m['rank']}</span>
                            <span class="badge-muted">{prec}</span>
                        </div>
                        <div class="card-title">{m['display_name']}</div>
                        <p class="card-text">
                            Accuracy: <strong>{m['accuracy']*100:.1f}%</strong> |
                            Time per question: <strong>{m['latency_ms']['bs1']['p50']:.1f} ms</strong> |
                            Size: <strong>{m['size_mb']:.0f} MB</strong>
                        </p>
                        <p class="card-reason">{m['explanation']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    return results
