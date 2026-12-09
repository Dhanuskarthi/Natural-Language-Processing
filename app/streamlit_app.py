"""CompressRoute: Streamlit Interactive Model Selector & Benchmarking Dashboard.

Enables natural language constraint-aware routing, interactive Pareto trade-off
visualizations, live model inference execution, and SQLite-backed feedback collection.
"""

from typing import Dict, Any, List
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
import onnxruntime as ort

# Add parent directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from selector.route import select, load_registry
from selector.constraint_parser import parse_constraints
from selector.pareto import compute_pareto_frontier
from app.database import init_db, save_feedback, get_feedback_records
from app.banking_intents import get_intent_label, format_intent_name, generate_chatbot_response
from app.inference import (
    resolve_model_paths,
    load_ort_session,
    load_fast_tokenizer,
    predict_with_session,
    demo_fallback_prediction,
)


st.set_page_config(
    page_title="CompressRoute | Intelligent Model Selector",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 800; color: #1E3A8A; margin-bottom: 0.2rem; }
    .subtitle { font-size: 1.05rem; color: #4B5563; margin-bottom: 1.5rem; }
    .metric-card { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 16px; margin-bottom: 12px; }
    .badge-pareto { background-color: #FEF3C7; color: #92400E; font-weight: 700; padding: 3px 8px; border-radius: 4px; font-size: 0.8rem; }
    .badge-int8 { background-color: #DCFCE7; color: #166534; font-weight: 700; padding: 3px 8px; border-radius: 4px; font-size: 0.8rem; }
    .badge-fp32 { background-color: #DBEAFE; color: #1E40AF; font-weight: 700; padding: 3px 8px; border-radius: 4px; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_cached_registry():
    """Loads and caches the registry."""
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
    """Reads optional HF_REPO_ID and HF_TOKEN from env or Streamlit secrets."""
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
    models_dir: str = "models"
) -> Dict[str, Any]:
    """Executes live ONNX + tokenizers inference, or returns honest demo mode fallback."""
    name = model_entry.get("name", "")
    repo_id, hf_token = _get_hf_credentials()

    with st.spinner("Loading model & tokenizer..."):
        onnx_file, tok_file, err = resolve_model_paths(
            model_name=name,
            models_dir=models_dir,
            hf_repo_id=repo_id,
            hf_token=hf_token,
        )

    if not (onnx_file and tok_file and os.path.exists(onnx_file) and os.path.exists(tok_file)):
        return demo_fallback_prediction(model_entry, text, reason=err)

    sess = load_onnx_session(onnx_file)
    tok = load_cached_tokenizer(tok_file)
    return predict_with_session(sess, tok, text, top_k=3)


# ==============================================================================
# UI HEADER
# ==============================================================================
st.markdown("<div class='main-title'>⚡ CompressRoute: Constraint-Aware NLP Model Selector</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Fine-tuned, distilled, and INT8 quantized models evaluated on real hardware — routed to fit your operational constraints.</div>", unsafe_allow_html=True)

# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
st.sidebar.header("🎯 Routing Constraints & Preset")

preset_choice = st.sidebar.selectbox(
    "Optimization Goal",
    options=["balanced", "fastest", "max_accuracy", "edge"],
    format_func=lambda x: {
        "balanced": "⚖️ Balanced (Speed + Accuracy)",
        "fastest": "🚀 Fastest (Lowest Latency)",
        "max_accuracy": "🎯 Max Accuracy",
        "edge": "📱 Edge / Minimal Memory"
    }[x]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Manual Constraint Overrides")

override_hw = st.sidebar.selectbox("Hardware", ["Auto-detect from text", "CPU", "Edge", "GPU"])
override_lat = st.sidebar.slider("Max Latency SLA (ms)", min_value=5, max_value=250, value=50, step=5)
enable_lat_cap = st.sidebar.checkbox("Enforce Latency Cap", value=False)

override_mem = st.sidebar.slider("Max Memory / Size (MB)", min_value=50, max_value=450, value=250, step=10)
enable_mem_cap = st.sidebar.checkbox("Enforce Memory Cap", value=False)

# Sample query buttons
st.sidebar.markdown("---")
st.sidebar.subheader("Quick-Fill Example Queries")
ex1 = st.sidebar.button("Banking Chatbot (< 20ms on CPU)")
ex2 = st.sidebar.button("Mobile Edge Assistant (< 130MB)")
ex3 = st.sidebar.button("Enterprise Banking (Max Accuracy)")

default_query = "bank chatbot, CPU only, under 20 ms"
if ex1:
    default_query = "bank chatbot, CPU only, under 20 ms"
elif ex2:
    default_query = "mobile edge banking assistant with < 130mb memory"
elif ex3:
    default_query = "bank chatbot on server CPU with max accuracy"

# Main Text Input
user_query = st.text_input("Describe your deployment scenario in plain English:", value=default_query)

# Apply overrides if enabled
active_query = user_query
if enable_lat_cap:
    active_query += f", under {override_lat} ms"
if enable_mem_cap:
    active_query += f", memory < {override_mem} MB"
if override_hw != "Auto-detect from text":
    active_query += f", {override_hw} only"

# Run Selector
results = select(active_query, preset=preset_choice)

# Tab Navigation
tab_recs, tab_charts, tab_try, tab_chatbot, tab_history = st.tabs([
    "🏆 Top Recommendations",
    "📊 Benchmarks & Pareto Trade-Off",
    "🧪 Live Inference ('Try It')",
    "🤖 Banking Chatbot",
    "💬 Feedback & History"
])

# ==============================================================================
# TAB 1: RECOMMENDATIONS
# ==============================================================================
with tab_recs:
    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.metric("Detected Task", results["detected_task"].replace("_", " ").title(), f"{results['task_confidence']*100:.1f}% confidence")
    with col_info2:
        lat_bound = f"<= {results['constraints']['max_latency_ms']} ms" if results['constraints']['max_latency_ms'] else "None"
        st.metric("Latency SLA", lat_bound)
    with col_info3:
        mem_bound = f"<= {results['constraints']['max_memory_mb']} MB" if results['constraints']['max_memory_mb'] else "None"
        st.metric("Memory Limit", mem_bound)

    st.markdown("---")

    if results["status"] == "no_fit":
        st.error(f"❌ **No Viable Model Fits All Constraints**\n\n{results['explanation']}")
    else:
        st.subheader("Top 3 Recommended Models")
        for model in results["top_models"]:
            rank = model["rank"]
            pareto_html = "<span class='badge-pareto'>★ PARETO OPTIMAL</span>" if model.get("is_pareto") else ""
            prec_html = f"<span class='badge-int8'>{model['precision']}</span>" if model['precision'] == "INT8" else f"<span class='badge-fp32'>{model['precision']}</span>"

            st.markdown(f"""
            <div class='metric-card'>
                <h4>#{rank}. {model['display_name']} {pareto_html} {prec_html}</h4>
                <p><b>Rationale:</b> {model['explanation']}</p>
            </div>
            """, unsafe_allow_html=True)

            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                st.metric("p95 Latency (BS=1)", f"{model['latency_ms']['bs1']['p95']:.1f} ms")
            with m_col2:
                st.metric("Throughput", f"{model['throughput']['bs1']:.1f} smp/s")
            with m_col3:
                st.metric("Model Size", f"{model['size_mb']:.1f} MB")
            with m_col4:
                st.metric("Banking77 Accuracy", f"{model['accuracy']*100:.2f}%")

# ==============================================================================
# TAB 2: BENCHMARK CHARTS
# ==============================================================================
with tab_charts:
    st.subheader("Pareto Frontier & Performance Curves")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        tradeoff_path = "reports/tradeoff_accuracy_latency.png"
        if os.path.exists(tradeoff_path):
            st.image(tradeoff_path, caption="Accuracy vs. p95 Latency (Bubble size = Model Disk Size)")
    with chart_col2:
        scaling_path = "reports/batch_scaling_latency.png"
        if os.path.exists(scaling_path):
            st.image(scaling_path, caption="Batch Scaling Latency (ms) across Batch Sizes")

    thr_path = "reports/throughput_scaling.png"
    if os.path.exists(thr_path):
        st.image(thr_path, caption="Throughput (samples/sec) across Batch Sizes", use_column_width=True)

# ==============================================================================
# TAB 3: LIVE INFERENCE ("TRY IT")
# ==============================================================================
with tab_try:
    st.subheader("🧪 Test Live Intent Classification on Real Models")
    st.write("Type a customer query to see real-time inference latency and predicted class on your local CPU.")

    test_input = st.text_input("Customer Query:", "I think my card was compromised and I want to cancel it.")

    registry = get_cached_registry()
    model_choices = {m["display_name"]: m for m in registry}
    selected_name = st.selectbox("Select Model to Run:", list(model_choices.keys()))

    if st.button("🚀 Run Live Inference"):
        chosen_model = model_choices[selected_name]
        with st.spinner("Processing..."):
            res = run_live_inference(chosen_model, test_input)
            if res.get("is_live"):
                intent_label = get_intent_label(res["intent_id"])
                readable_intent = format_intent_name(intent_label)
                st.success(f"⚡ **Live Local CPU Execution** | **Predicted Intent:** `{readable_intent}` (ID `{res['intent_id']}`) | **Confidence:** `{res['confidence']*100:.1f}%` | **Execution Latency:** `{res['latency_ms']} ms`")
            else:
                st.warning("⚠️ Live prediction is not available in this cloud demo because model files are not included. Run the app locally after training to try it. Benchmark numbers below are real measurements.")
                if res.get("latency_ms") is not None:
                    st.info(f"📊 **Measured Benchmark Latency (p50, batch size 1):** `{res['latency_ms']} ms`")

# ==============================================================================
# TAB 4: USER FEEDBACK
# ==============================================================================
with tab_history:
    st.subheader("💬 Recommendation Feedback")
    st.write("Help improve CompressRoute by rating the recommendations.")

    if results["status"] == "success" and results["top_models"]:
        recommended_model_name = results["top_models"][0]["display_name"]
        st.write(f"Current #1 Recommendation: **{recommended_model_name}**")

        fb_col1, fb_col2 = st.columns(2)
        with fb_col1:
            rating_choice = st.radio("Rating:", ["👍 Good Recommendation", "👎 Poor Recommendation"], horizontal=True)
        with fb_col2:
            comment_text = st.text_input("Optional Notes / Context:")

        if st.button("Submit Feedback"):
            rating_val = 1 if "Good" in rating_choice else -1
            rec_id = save_feedback(active_query, recommended_model_name, rating_val, comment_text)
            st.success(f"Feedback saved to SQLite (Record #{rec_id})! Thank you.")

    st.markdown("---")
    st.subheader("Recent Feedback Log")
    records = get_feedback_records(limit=10)
    if records:
        st.dataframe(pd.DataFrame(records), use_container_width=True)
    else:
        st.info("No feedback entries recorded yet.")

# ==============================================================================
# TAB 5: INTERACTIVE BANKING CHATBOT
# ==============================================================================
with tab_chatbot:
    st.subheader("🤖 Banking Support Chatbot (Powered by Compressed Models)")
    st.write("Chat with the banking assistant. Each message is classified into one of 77 Banking77 intents using your selected ONNX model.")

    registry = get_cached_registry()
    onnx_models = [m for m in registry if "onnx" in m["name"]]
    bot_choices = {m["display_name"]: m for m in (onnx_models if onnx_models else registry)}

    col_bot1, col_bot2 = st.columns([3, 1])
    with col_bot1:
        # Default to distilled student INT8 if present
        default_idx = 0
        choice_names = list(bot_choices.keys())
        for idx, cname in enumerate(choice_names):
            if "Student" in cname and "INT8" in cname:
                default_idx = idx
                break
        bot_model_name = st.selectbox("Chatbot Inference Backend:", choice_names, index=default_idx, key="chatbot_model_select")
    with col_bot2:
        if st.button("🗑️ Clear Chat"):
            st.session_state["chat_history"] = []

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": "👋 Hello! I'm the CompressRoute Banking Assistant. Ask me anything about cards, transfers, PINs, top-ups, or account verification.",
                "meta": None
            }
        ]

    # Quick-fill sample buttons
    st.caption("Quick sample questions:")
    q_cols = st.columns(4)
    sample_prompts = [
        "I lost my debit card and need to freeze it",
        "My contactless payment is not working",
        "How long does a bank transfer take?",
        "I forgot my app passcode"
    ]
    clicked_sample = None
    for idx, sp in enumerate(sample_prompts):
        if q_cols[idx].button(sp, key=f"sample_chat_{idx}"):
            clicked_sample = sp

    with st.form("chatbot_input_form", clear_on_submit=True):
        typed_msg = st.text_input("Ask a banking question:", placeholder="e.g., Why was I charged an extra fee on my card?")
        submitted_chat = st.form_submit_button("Send Message")

    active_msg = clicked_sample if clicked_sample else (typed_msg.strip() if submitted_chat and typed_msg.strip() else None)

    if active_msg:
        st.session_state["chat_history"].append({"role": "user", "content": active_msg, "meta": None})
        chosen_bot_model = bot_choices[bot_model_name]
        res = run_live_inference(chosen_bot_model, active_msg)

        if res.get("is_live"):
            intent_label = get_intent_label(res["intent_id"])
            readable = format_intent_name(intent_label)
            reply_text = generate_chatbot_response(intent_label)
            meta_info = f"Model: {bot_model_name} | Intent: `{readable}` | Confidence: {res['confidence']*100:.1f}% | Latency: {res['latency_ms']} ms"
            st.session_state["chat_history"].append({"role": "assistant", "content": reply_text, "meta": meta_info})
        else:
            lat_str = f" (Measured benchmark p50 latency: {res['latency_ms']} ms)" if res.get("latency_ms") is not None else ""
            reply_text = (
                "⚠️ Live chatbot prediction is not available in this cloud demo because ONNX model files are not included. "
                f"Run the app locally after training to chat with real intent classification.{lat_str}"
            )
            st.session_state["chat_history"].append({"role": "assistant", "content": reply_text, "meta": None})

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])
