"""CompressRoute: Constraint-Aware NLP Model Selector & 32-bit vs 8-bit Dashboard."""

from typing import Dict, Any, List
import os
import sys
import streamlit as st

# Ensure repository root is on sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from selector.route import load_registry
from app.inference import (
    resolve_model_paths,
    load_ort_session,
    load_fast_tokenizer,
    predict_with_session,
    demo_fallback_prediction,
)
from app.ui.recommend_tab import render_recommend_tab
from app.ui.compare_tab import render_compare_tab
from app.ui.chatbot_tab import render_chatbot_tab
from app.ui.charts_tab import render_charts_tab
from app.ui.about_tab import render_about_tab


st.set_page_config(
    page_title="CompressRoute | Model Selector",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-mode + Teal (#2DD4BF) responsive styling
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 100%; overflow-x: hidden; }
        .main-title { font-size: 2rem; font-weight: 800; color: #F8FAFC; margin-bottom: 0.2rem; }
        .subtitle { font-size: 1rem; color: #CBD5E1; margin-bottom: 1.2rem; }
        .chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 0.6rem 0 1.2rem 0; }
        .chip {
            background-color: #1E293B;
            border: 1px solid #334155;
            color: #E2E8F0;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.88rem;
        }
        .card-featured {
            background-color: #1E293B;
            border: 2px solid #2DD4BF;
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }
        .card-secondary {
            background-color: #1E293B;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .badge-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
        .badge-teal {
            background-color: #134E4A;
            color: #2DD4BF;
            font-weight: 700;
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 0.8rem;
        }
        .badge-muted {
            background-color: #334155;
            color: #E2E8F0;
            font-weight: 600;
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 0.8rem;
        }
        .card-title-lg { color: #F8FAFC; margin: 4px 0 8px 0; font-size: 1.35rem; }
        .card-title { color: #F8FAFC; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
        .card-text { color: #CBD5E1; font-size: 0.92rem; margin-bottom: 6px; }
        .card-reason { color: #E2E8F0; font-size: 0.95rem; margin: 0; line-height: 1.45; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_cached_registry() -> List[Dict[str, Any]]:
    """Loads and caches benchmark/results/registry.json."""
    return load_registry("benchmark/results/registry.json")


@st.cache_resource
def load_onnx_session(onnx_path: str):
    """Loads and caches ONNX Runtime inference session."""
    return load_ort_session(onnx_path, num_threads=4)


@st.cache_resource
def load_cached_tokenizer(tok_path: str):
    """Loads and caches fast `tokenizers.Tokenizer`."""
    return load_fast_tokenizer(tok_path)


def _get_hf_credentials():
    """Reads optional HF_REPO_ID and HF_TOKEN from environment or Streamlit secrets."""
    repo_id = os.environ.get("HF_REPO_ID")
    hf_token = os.environ.get("HF_TOKEN")
    try:
        if not repo_id and "HF_REPO_ID" in st.secrets:
            repo_id = st.secrets["HF_REPO_ID"]
        if not hf_token and "HF_TOKEN" in st.secrets:
            hf_token = st.secrets["HF_TOKEN"]
    except Exception:
        pass
    return repo_id, hf_token


def run_live_inference(
    model_entry: Dict[str, Any],
    text: str,
    models_dir: str = "models",
) -> Dict[str, Any]:
    """Executes live ONNX + tokenizers inference, or returns honest demo mode fallback."""
    name = model_entry.get("name", "")
    repo_id, hf_token = _get_hf_credentials()
    if not repo_id and models_dir == "models":
        repo_id = "Dhanuskarthi/compressroute-models"

    with st.spinner("Loading model and tokenizer..."):
        onnx_file, tok_file, err = resolve_model_paths(
            model_name=name,
            models_dir=models_dir,
            hf_repo_id=repo_id,
            hf_token=hf_token,
        )

    if not (onnx_file and tok_file and os.path.exists(onnx_file) and os.path.exists(tok_file)):
        return demo_fallback_prediction(model_entry, text, reason=err)

    try:
        sess = load_onnx_session(onnx_file)
        tok = load_cached_tokenizer(tok_file)
        return predict_with_session(sess, tok, text, top_k=3)
    except Exception as exc:
        return demo_fallback_prediction(model_entry, text, reason=f"Inference error: {exc}")


def _init_sidebar_state() -> None:
    """Initializes default sidebar widget values in session_state."""
    defaults = {
        "query_input": "bank chatbot, CPU only, under 25 ms",
        "preset_select": "balanced",
        "hw_select": "Auto-detect",
        "lat_cap_on": False,
        "lat_slider": 50,
        "mem_cap_on": False,
        "mem_slider": 250,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main() -> None:
    """Main Streamlit application entrypoint."""
    _init_sidebar_state()

    try:
        registry = get_cached_registry()
    except FileNotFoundError as exc:
        st.error(f"Could not load model registry: {exc}")
        return

    # Header + 4 summary metric cards from registry.json
    st.markdown("<div class='main-title'>CompressRoute</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>Compare 32-bit vs 8-bit NLP models and pick the best fit for your speed, size, and accuracy limits.</div>",
        unsafe_allow_html=True,
    )

    best_acc_model = max(registry, key=lambda m: m["accuracy"])
    smallest_model = min(registry, key=lambda m: m["size_mb"])
    fastest_model = min(registry, key=lambda m: m["latency_ms"]["bs1"]["p50"])

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Best Accuracy", f"{best_acc_model['accuracy']*100:.2f}%", best_acc_model["family"])
    h2.metric("Smallest Model", f"{smallest_model['size_mb']:.1f} MB", smallest_model["precision"])
    h3.metric("Fastest (p50)", f"{fastest_model['latency_ms']['bs1']['p50']:.2f} ms", fastest_model["family"])
    h4.metric("Model Versions", str(len(registry)), "32-bit & 8-bit")

    st.markdown("---")

    # Clean Sidebar
    st.sidebar.header("Settings")
    preset_choice = st.sidebar.selectbox(
        "Goal",
        options=["balanced", "fastest", "max_accuracy", "edge"],
        format_func=lambda x: {
            "balanced": "Balanced",
            "fastest": "Fastest",
            "max_accuracy": "Max Accuracy",
            "edge": "Edge (Small Size)",
        }[x],
        key="preset_select",
    )

    override_hw = st.sidebar.selectbox("Hardware", ["Auto-detect", "CPU", "Edge", "GPU"], key="hw_select")
    enable_lat_cap = st.sidebar.checkbox("Set Max Latency (ms)", key="lat_cap_on")
    override_lat = st.sidebar.slider("Max Latency (ms)", 5, 250, step=5, key="lat_slider", disabled=not enable_lat_cap)
    enable_mem_cap = st.sidebar.checkbox("Set Max Size (MB)", key="mem_cap_on")
    override_mem = st.sidebar.slider("Max Size (MB)", 50, 450, step=10, key="mem_slider", disabled=not enable_mem_cap)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Examples")
    if st.sidebar.button("Fast CPU (< 25 ms)", use_container_width=True):
        st.session_state["query_input"] = "bank chatbot, CPU only, under 25 ms"
        st.session_state["preset_select"] = "fastest"
        st.rerun()
    if st.sidebar.button("Edge Device (< 130 MB)", use_container_width=True):
        st.session_state["query_input"] = "mobile edge banking assistant under 130 mb"
        st.session_state["preset_select"] = "edge"
        st.rerun()
    if st.sidebar.button("Max Accuracy Server", use_container_width=True):
        st.session_state["query_input"] = "bank chatbot on CPU server with max accuracy"
        st.session_state["preset_select"] = "max_accuracy"
        st.rerun()

    if st.sidebar.button("Reset", use_container_width=True):
        st.session_state["query_input"] = "bank chatbot, CPU only, under 25 ms"
        st.session_state["preset_select"] = "balanced"
        st.session_state["hw_select"] = "Auto-detect"
        st.session_state["lat_cap_on"] = False
        st.session_state["mem_cap_on"] = False
        st.rerun()

    # Main Need Input
    user_query = st.text_input("Describe what you need:", key="query_input")
    active_query = user_query
    if enable_lat_cap:
        active_query += f", under {override_lat} ms"
    if enable_mem_cap:
        active_query += f", memory < {override_mem} MB"
    if override_hw != "Auto-detect":
        active_query += f", {override_hw} only"

    # 5 Clean Tabs
    tab_rec, tab_cmp, tab_chat, tab_charts, tab_about = st.tabs([
        "Recommend",
        "32-bit vs 8-bit",
        "Chatbot",
        "Charts",
        "About and Limits",
    ])

    with tab_rec:
        rec_results = render_recommend_tab(active_query, preset_choice, registry)

    with tab_cmp:
        render_compare_tab(registry)

    with tab_chat:
        render_chatbot_tab(registry, run_live_inference)

    with tab_charts:
        render_charts_tab(registry)

    with tab_about:
        top_name = ""
        if rec_results.get("status") == "success" and rec_results.get("top_models"):
            top_name = rec_results["top_models"][0]["display_name"]
        render_about_tab(active_query, top_name)


if __name__ == "__main__":
    main()
