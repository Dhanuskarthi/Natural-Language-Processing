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

# Modern dark-mode + Teal (#2DD4BF) animated styling, hidden sidebar, 1100px max width
st.markdown(
    """
    <style>
        [data-testid="stSidebar"] { display: none; }
        [data-testid="collapsedControl"] { display: none; }

        /* Animated subtle aurora backdrop */
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 12% 10%, rgba(45, 212, 191, 0.11), transparent 38%),
                radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.08), transparent 40%),
                radial-gradient(circle at 50% 90%, rgba(20, 184, 166, 0.06), transparent 45%),
                #0B1120;
            background-attachment: fixed;
        }
        [data-testid="stHeader"] {
            background: rgba(11, 17, 32, 0.65);
            backdrop-filter: blur(10px);
        }

        @keyframes fadeSlideDown {
            from { opacity: 0; transform: translateY(-10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes chatSlideIn {
            from { opacity: 0; transform: translateY(10px) scale(0.99); }
            to { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes pulseDot {
            0%, 100% { transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(45, 212, 191, 0.55); }
            50% { transform: scale(1.15); opacity: 0.9; box-shadow: 0 0 0 6px rgba(45, 212, 191, 0); }
        }
        @keyframes shimmerTitle {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        .block-container {
            padding-top: 2.25rem;
            padding-bottom: 2.5rem;
            max-width: 1100px;
            margin: 0 auto;
            overflow-x: hidden;
        }

        /* Hero Header */
        .hero-wrap {
            animation: fadeSlideDown 0.45s cubic-bezier(0.16, 1, 0.3, 1);
            padding: 0.5rem 0 1rem 0;
        }
        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(19, 78, 74, 0.45);
            border: 1px solid rgba(45, 212, 191, 0.35);
            color: #99F6E4;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-bottom: 0.65rem;
            backdrop-filter: blur(8px);
        }
        .hero-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #2DD4BF;
            display: inline-block;
            animation: pulseDot 2.2s infinite ease-in-out;
        }
        .main-title {
            font-size: 2.35rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(120deg, #F8FAFC 0%, #99F6E4 45%, #38BDF8 100%);
            background-size: 200% 200%;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: shimmerTitle 8s ease infinite;
            margin-bottom: 0.3rem;
            line-height: 1.15;
        }
        .subtitle {
            font-size: 1.02rem;
            color: #CBD5E1;
            margin-bottom: 0.5rem;
            line-height: 1.5;
        }

        /* Modern Pill Tabs */
        [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(30, 41, 59, 0.55);
            padding: 6px;
            border-radius: 14px;
            border: 1px solid rgba(51, 65, 85, 0.7);
            backdrop-filter: blur(10px);
            margin-bottom: 0.75rem;
        }
        [data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 8px 18px !important;
            font-weight: 600 !important;
            color: #CBD5E1 !important;
            transition: all 0.2s ease !important;
        }
        [data-baseweb="tab"]:hover {
            background: rgba(45, 212, 191, 0.1) !important;
            color: #F8FAFC !important;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            background: linear-gradient(135deg, rgba(45, 212, 191, 0.22), rgba(56, 189, 248, 0.14)) !important;
            color: #2DD4BF !important;
            border: 1px solid rgba(45, 212, 191, 0.4) !important;
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Animated Chat Bubbles */
        [data-testid="stChatMessage"] {
            animation: chatSlideIn 0.32s cubic-bezier(0.16, 1, 0.3, 1);
            background: rgba(30, 41, 59, 0.65);
            border: 1px solid rgba(51, 65, 85, 0.75);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
            backdrop-filter: blur(10px);
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        [data-testid="stChatMessage"]:hover {
            border-color: rgba(45, 212, 191, 0.35);
        }

        /* Chat Welcome Card */
        .chat-welcome {
            animation: chatSlideIn 0.4s cubic-bezier(0.16, 1, 0.3, 1);
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(45, 212, 191, 0.3);
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            margin: 0.5rem 0 1rem 0;
            backdrop-filter: blur(12px);
            box-shadow: 0 10px 30px -12px rgba(0, 0, 0, 0.5);
        }
        .chat-welcome-title {
            color: #F8FAFC;
            font-size: 1.08rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .chat-welcome-sub {
            color: #CBD5E1;
            font-size: 0.92rem;
            margin: 0;
            line-height: 1.5;
        }

        /* Glass Buttons */
        .stButton > button {
            border-radius: 10px !important;
            border: 1px solid rgba(71, 85, 105, 0.8) !important;
            background: rgba(30, 41, 59, 0.72) !important;
            color: #E2E8F0 !important;
            font-weight: 500 !important;
            transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
        }
        .stButton > button:hover {
            border-color: #2DD4BF !important;
            background: rgba(19, 78, 74, 0.45) !important;
            color: #FFFFFF !important;
            transform: translateY(-1px);
            box-shadow: 0 6px 18px -6px rgba(45, 212, 191, 0.35);
        }
        .stButton > button:active {
            transform: translateY(0);
        }

        /* Chat Input Glow */
        [data-testid="stChatInput"] > div {
            border-radius: 14px !important;
            border: 1px solid rgba(71, 85, 105, 0.85) !important;
            background: rgba(15, 23, 42, 0.85) !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        [data-testid="stChatInput"] > div:focus-within {
            border-color: #2DD4BF !important;
            box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.18) !important;
        }

        /* Glass Recommendation Cards */
        .card-featured {
            animation: chatSlideIn 0.38s cubic-bezier(0.16, 1, 0.3, 1);
            background: linear-gradient(145deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.9));
            border: 1.5px solid #2DD4BF;
            border-radius: 14px;
            padding: 20px 22px;
            margin-bottom: 14px;
            backdrop-filter: blur(12px);
            box-shadow: 0 12px 32px -12px rgba(45, 212, 191, 0.22);
            transition: transform 0.22s ease, box-shadow 0.22s ease;
        }
        .card-featured:hover {
            transform: translateY(-2px);
            box-shadow: 0 16px 36px -12px rgba(45, 212, 191, 0.34);
        }
        .card-secondary {
            animation: chatSlideIn 0.42s cubic-bezier(0.16, 1, 0.3, 1);
            background: rgba(30, 41, 59, 0.7);
            border: 1px solid rgba(51, 65, 85, 0.85);
            border-radius: 12px;
            padding: 15px 18px;
            margin-bottom: 12px;
            backdrop-filter: blur(10px);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .card-secondary:hover {
            transform: translateY(-1px);
            border-color: rgba(45, 212, 191, 0.45);
        }
        .badge-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
        .badge-teal {
            background-color: rgba(19, 78, 74, 0.75);
            border: 1px solid rgba(45, 212, 191, 0.35);
            color: #2DD4BF;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
        }
        .badge-muted {
            background-color: rgba(51, 65, 85, 0.75);
            color: #E2E8F0;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
        }
        .card-title-lg { color: #F8FAFC; margin: 4px 0 8px 0; font-size: 1.35rem; }
        .card-title { color: #F8FAFC; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
        .card-text { color: #CBD5E1; font-size: 0.92rem; margin-bottom: 6px; }
        .card-reason { color: #E2E8F0; font-size: 0.95rem; margin: 0; line-height: 1.5; }
        .app-footer {
            color: #94A3B8;
            font-size: 0.85rem;
            text-align: center;
            margin-top: 1.5rem;
            padding-top: 0.85rem;
            border-top: 1px solid rgba(51, 65, 85, 0.6);
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
            }
        }
        @media (max-width: 640px) {
            .block-container { padding-left: 0.75rem; padding-right: 0.75rem; padding-top: 1.5rem; }
            .main-title { font-size: 1.7rem; }
            [data-baseweb="tab"] { padding: 6px 10px !important; font-size: 0.88rem !important; }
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
    except Exception:
        return demo_fallback_prediction(
            model_entry,
            text,
            reason="Model could not be loaded on this machine; switched to demo mode.",
        )


def main() -> None:
    """Main Streamlit application entrypoint."""
    try:
        registry = get_cached_registry()
    except FileNotFoundError as exc:
        st.error(f"Could not load model registry: {exc}")
        return

    if "active_query" not in st.session_state:
        st.session_state["active_query"] = "bank chatbot, CPU only, under 25 ms"

    # Clean Animated Hero Header
    st.markdown(
        """
        <div class='hero-wrap'>
            <div class='hero-pill'><span class='hero-dot'></span>Banking77 &middot; 77 Intents &middot; ONNX 32-bit &amp; 8-bit</div>
            <div class='main-title'>CompressRoute</div>
            <div class='subtitle'>Smaller, faster language models: try the chatbot, or find the right model for your needs.</div>
        </div>
        """,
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
