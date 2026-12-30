"""CompressRoute: Simple, clean Streamlit interface for Banking77 chatbot and model selection."""

from typing import Dict, Any, List
import os
import subprocess
import sys
import streamlit as st
import streamlit.components.v1 as components

# Ensure repository root is on sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from selector.route import load_registry
from app.banking_intents import BANKING77_LABELS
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
from app.ui.theme import inject_theme


st.set_page_config(
    page_title="CompressRoute",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_theme()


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


def _compute_hero_stats(registry: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes hero summary metrics dynamically from registry.json and BANKING77_LABELS."""
    onnx_models = [m for m in registry if "onnx" in m["name"]]
    fp32_by_fam = {m["family"]: m for m in onnx_models if m["precision"] == "FP32"}
    int8_by_fam = {m["family"]: m for m in onnx_models if m["precision"] == "INT8"}

    size_ratios = []
    speed_ratios = []
    for fam, fp32_m in fp32_by_fam.items():
        int8_m = int8_by_fam.get(fam)
        if not int8_m:
            continue
        size_ratios.append(fp32_m["size_mb"] / max(int8_m["size_mb"], 0.01))
        speed_ratios.append(fp32_m["latency_ms"]["bs1"]["p50"] / max(int8_m["latency_ms"]["bs1"]["p50"], 0.01))

    avg_smaller = sum(size_ratios) / len(size_ratios) if size_ratios else 1.0
    avg_faster = sum(speed_ratios) / len(speed_ratios) if speed_ratios else 1.0
    return {
        "intents": len(BANKING77_LABELS),
        "onnx_count": len(onnx_models),
        "smaller_x": round(avg_smaller, 1),
        "faster_x": round(avg_faster, 1),
    }


def _render_hero_stats_countup(stats: Dict[str, Any]) -> None:
    """Renders 4 hero stat tiles with count-up animation respecting prefers-reduced-motion."""
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{ background: transparent; font-family: system-ui, -apple-system, sans-serif; color: #F8FAFC; }}
      .grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
      }}
      .tile {{
        background: rgba(30, 41, 59, 0.72);
        border: 1px solid rgba(51, 65, 85, 0.85);
        border-radius: 12px;
        padding: 10px 12px;
      }}
      .val {{
        font-size: 1.35rem;
        font-weight: 800;
        color: #2DD4BF;
        font-variant-numeric: tabular-nums;
      }}
      .lbl {{
        font-size: 0.78rem;
        color: #CBD5E1;
        margin-top: 2px;
      }}
      @media (max-width: 640px) {{
        .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      }}
    </style>
    </head>
    <body>
      <div class="grid">
        <div class="tile"><div class="val" data-target="{stats['intents']}" data-dec="0" data-suffix="">{stats['intents']}</div><div class="lbl">Banking intents</div></div>
        <div class="tile"><div class="val" data-target="{stats['onnx_count']}" data-dec="0" data-suffix="">{stats['onnx_count']}</div><div class="lbl">ONNX models</div></div>
        <div class="tile"><div class="val" data-target="{stats['smaller_x']}" data-dec="1" data-suffix="x">{stats['smaller_x']}x</div><div class="lbl">Smaller (8-bit avg)</div></div>
        <div class="tile"><div class="val" data-target="{stats['faster_x']}" data-dec="1" data-suffix="x">{stats['faster_x']}x</div><div class="lbl">Faster (8-bit avg)</div></div>
      </div>
      <script>
        (function() {{
          if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
          const els = document.querySelectorAll('.val');
          const dur = 650;
          const start = performance.now();
          function tick(now) {{
            const p = Math.min(1, (now - start) / dur);
            els.forEach(el => {{
              const t = parseFloat(el.dataset.target);
              const dec = parseInt(el.dataset.dec, 10);
              const suf = el.dataset.suffix || '';
              el.textContent = (t * p).toFixed(dec) + suf;
            }});
            if (p < 1) requestAnimationFrame(tick);
          }}
          requestAnimationFrame(tick);
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=138)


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
            <div class='hero-orb hero-orb-1' aria-hidden='true'></div>
            <div class='hero-orb hero-orb-2' aria-hidden='true'></div>
            <div class='hero-content'>
                <div class='hero-pill'><span class='hero-dot'></span>Banking77 &middot; 77 Intents &middot; ONNX 32-bit &amp; 8-bit</div>
                <div class='main-title'>CompressRoute</div>
                <div class='subtitle'>Smaller, faster language models: try the chatbot, or find the right model for your needs.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_hero_stats_countup(_compute_hero_stats(registry))

    with st.expander("How to use this demo", expanded=False):
        st.markdown(
            """
            1. **Try the Chatbot**: Pick a sample question or type any banking question to see the predicted intent, confidence bar, and speed.
            2. **Compare 32-bit vs 8-bit live**: Turn on **Compare 32-bit vs 8-bit** to run your question through both sizes side by side.
            3. **Find a model**: Switch to **Find a model**, describe your hardware and speed/size limits, and inspect the best match.
            4. **Explore benchmarks**: Open **32-bit vs 8-bit** to slide between 32-bit and 8-bit and view the full benchmark charts.
            """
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
