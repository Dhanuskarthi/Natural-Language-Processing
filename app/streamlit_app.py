"""CompressRoute: Simple, clean Streamlit interface for Banking77 chatbot and model selection."""

from typing import Dict, Any, List
import os
import subprocess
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
from app.ui.about_tab import render_about_tab


st.set_page_config(
    page_title="CompressRoute",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark-mode + Teal (#2DD4BF) clean styling, hidden sidebar, 1100px max width
st.markdown(
    """
    <style>
        [data-testid="stSidebar"] { display: none; }
        [data-testid="collapsedControl"] { display: none; }
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 2.5rem;
            max-width: 1100px;
            margin: 0 auto;
            overflow-x: hidden;
        }
        .main-title { font-size: 2rem; font-weight: 800; color: #F8FAFC; margin-bottom: 0.25rem; }
        .subtitle { font-size: 1rem; color: #CBD5E1; margin-bottom: 1.25rem; }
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
        .app-footer {
            color: #94A3B8;
            font-size: 0.85rem;
            text-align: center;
            margin-top: 1.5rem;
            padding-top: 0.75rem;
            border-top: 1px solid #1E293B;
        }
        @media (max-width: 640px) {
            .block-container { padding-left: 0.75rem; padding-right: 0.75rem; padding-top: 1.5rem; }
            .main-title { font-size: 1.55rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_cached_registry() -> List[Dict[str, Any]]:
    """Loads and caches benchmark/results/registry.json."""
    return load_registry("benchmark/results/registry.json")


@st.cache_data
def get_git_commit_short() -> str:
    """Returns short git commit hash if available."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return ""


@st.cache_resource
def load_onnx_session(onnx_path: str):
    """Loads and caches ONNX Runtime inference session."""
    return load_ort_session(onnx_path, num_threads=4)


@st.cache_resource
def load_cached_tokenizer(tok_path: str):
    """Loads and caches fast tokenizer."""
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


def main() -> None:
    """Main Streamlit application entrypoint."""
    try:
        registry = get_cached_registry()
    except FileNotFoundError as exc:
        st.error(f"Could not load model registry: {exc}")
        return

    if "active_query" not in st.session_state:
        st.session_state["active_query"] = "bank chatbot, CPU only, under 25 ms"

    # Clean Header
    st.markdown("<div class='main-title'>CompressRoute</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>Smaller, faster language models: try the chatbot, or find the right model for your needs.</div>",
        unsafe_allow_html=True,
    )

    # 3 Clean Tabs (Chatbot default)
    tab_chat, tab_find, tab_cmp = st.tabs([
        "Chatbot",
        "Find a model",
        "32-bit vs 8-bit",
    ])

    with tab_chat:
        render_chatbot_tab(registry, run_live_inference)

    with tab_find:
        rec_results = render_recommend_tab(registry)
        if rec_results.get("status") == "success" and rec_results.get("top_models"):
            st.session_state["last_recommended_model"] = rec_results["top_models"][0]["display_name"]

    with tab_cmp:
        render_compare_tab(registry)

    st.markdown("---")
    with st.expander("About this project, limits and feedback", expanded=False):
        render_about_tab(
            st.session_state.get("active_query", ""),
            st.session_state.get("last_recommended_model", ""),
            registry=registry,
            infer_fn=run_live_inference,
        )

    commit_hash = get_git_commit_short()
    commit_part = f" | Build {commit_hash}" if commit_hash else ""
    st.markdown(
        f"<div class='app-footer'>CompressRoute | Dhanuskarthi & Kishore | Banking77 demo, not a real bank assistant{commit_part}</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
