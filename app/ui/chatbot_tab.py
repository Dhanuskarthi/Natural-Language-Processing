"""Banking77 Intent Chatbot tab with 32-bit vs 8-bit live Compare toggle."""

from typing import Dict, Any, List, Callable, Optional
import os
import streamlit as st

from selector.route import select
from app.banking_intents import generate_chatbot_response, format_intent_name
from app.database import save_feedback
from app.inference import MODEL_FILE_MAP


SAMPLE_QUESTIONS: List[str] = [
    "I lost my card and need to freeze it",
    "My contactless payment is not working",
    "How long does a bank transfer take?",
    "I forgot my app passcode",
    "Why was I charged an extra fee?",
]


def _get_available_chatbot_models(registry: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Returns ONNX models that are loaded locally (or all ONNX models in demo mode)."""
    onnx_models = [m for m in registry if m["name"] in MODEL_FILE_MAP]
    local_loaded = [
        m for m in onnx_models
        if os.path.exists(MODEL_FILE_MAP[m["name"]]["onnx"])
    ]
    return local_loaded if local_loaded else onnx_models


def _get_default_model_name(available: List[Dict[str, Any]]) -> str:
    """Picks the model recommended by the selector for 'bank chatbot, CPU only'."""
    try:
        rec = select("bank chatbot, CPU only", preset="balanced")
        if rec.get("status") == "success" and rec.get("top_models"):
            rec_name = rec["top_models"][0]["name"]
            if any(m["name"] == rec_name for m in available):
                return rec_name
    except Exception:
        pass
    return available[0]["name"] if available else ""


def _find_pair_models(
    selected_model: Dict[str, Any],
    registry: List[Dict[str, Any]],
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Finds the 32-bit (FP32) and 8-bit (INT8) ONNX pair for the selected model family."""
    name = selected_model["name"]
    prefix = name.replace("_int8", "").replace("_fp32", "")
    fp32_name = f"{prefix}_fp32"
    int8_name = f"{prefix}_int8"
    by_name = {m["name"]: m for m in registry}
    return {
        "fp32": by_name.get(fp32_name),
        "int8": by_name.get(int8_name),
    }


def render_chatbot_tab(
    registry: List[Dict[str, Any]],
    infer_fn: Callable[[Dict[str, Any], str], Dict[str, Any]],
) -> None:
    """Renders the Banking77 Support Chatbot tab."""
    st.subheader("Banking77 Support Chatbot")
    st.caption("Disclaimer: This is a demo classifier for 77 banking intents, not a real bank assistant.")

    available_models = _get_available_chatbot_models(registry)
    if not available_models:
        st.error("No ONNX models found in registry.")
        return

    model_by_display = {m["display_name"]: m for m in available_models}
    display_names = list(model_by_display.keys())

    default_name = _get_default_model_name(available_models)
    default_idx = next(
        (i for i, m in enumerate(available_models) if m["name"] == default_name),
        0,
    )

    c_sel, c_cmp, c_clr = st.columns([3, 2, 1])
    with c_sel:
        selected_display = st.selectbox(
            "Chatbot Model",
            display_names,
            index=default_idx,
            key="chatbot_model_select",
        )
    with c_cmp:
        compare_mode = st.toggle(
            "Compare 32-bit vs 8-bit",
            value=False,
            key="chatbot_compare_toggle",
        )
    with c_clr:
        st.write("")
        if st.button("Clear chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.session_state["last_compare"] = None
            st.rerun()

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": "Hello! Ask me a banking question about cards, transfers, PINs, fees, or verification.",
                "caption": None,
                "top3": [],
                "query": None,
                "model_name": None,
            }
        ]
    if "last_compare" not in st.session_state:
        st.session_state["last_compare"] = None

    # 5 sample question buttons
    st.write("Sample questions:")
    btn_cols = st.columns(5)
    clicked_sample = None
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        if btn_cols[idx].button(q, key=f"chat_sample_{idx}", use_container_width=True):
            clicked_sample = q

    typed_prompt = st.chat_input("Ask a banking question...")
    active_prompt = clicked_sample or typed_prompt

    chosen_model = model_by_display[selected_display]

    if active_prompt:
        st.session_state["chat_history"].append(
            {
                "role": "user",
                "content": active_prompt,
                "caption": None,
                "top3": [],
                "query": active_prompt,
                "model_name": None,
            }
        )

        res = infer_fn(chosen_model, active_prompt)

        if res.get("is_live"):
            conf = res["confidence"]
            lat = res["latency_ms"]
            intent_lbl = res["intent_label"]
            readable = res["readable_name"]

            if conf < 0.5:
                reply_text = "I am not sure, did you mean one of these?"
                top3 = res.get("top3", [])
            else:
                reply_text = res["reply"]
                top3 = []

            caption = (
                f"Model: {selected_display} | Intent: {readable} ({intent_lbl}) | "
                f"Confidence: {conf * 100:.1f}% | Latency: {lat:.2f} ms"
            )
        else:
            readable = res.get("readable_name", "Unknown")
            intent_lbl = res.get("intent_label", "")
            bench_lat = res.get("latency_ms")
            lat_note = f" | Benchmark p50: {bench_lat:.2f} ms" if bench_lat is not None else ""
            err_note = f" | Reason: {res['error']}" if res.get("error") else ""
            reply_text = res["reply"]
            top3 = []
            caption = f"Mode: {res.get('mode', 'demo mode (no model loaded)')} | Keyword match: {readable} ({intent_lbl}){lat_note}{err_note}"

        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": reply_text,
                "caption": caption,
                "top3": top3,
                "query": active_prompt,
                "model_name": selected_display,
            }
        )

        if compare_mode:
            pair = _find_pair_models(chosen_model, registry)
            fp32_res = infer_fn(pair["fp32"], active_prompt) if pair["fp32"] else None
            int8_res = infer_fn(pair["int8"], active_prompt) if pair["int8"] else None
            st.session_state["last_compare"] = {
                "query": active_prompt,
                "fp32_model": pair["fp32"]["display_name"] if pair["fp32"] else "32-bit (FP32) unavailable",
                "int8_model": pair["int8"]["display_name"] if pair["int8"] else "8-bit (INT8) unavailable",
                "fp32": fp32_res,
                "int8": int8_res,
            }
        else:
            st.session_state["last_compare"] = None

    # Render chat messages
    for msg_idx, msg in enumerate(st.session_state["chat_history"]):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("caption"):
                st.caption(msg["caption"])

            # Top-3 disambiguation buttons when confidence < 0.5
            if msg.get("top3"):
                t_cols = st.columns(len(msg["top3"]))
                for c_idx, opt in enumerate(msg["top3"]):
                    btn_label = f"{opt['readable_name']} ({opt['confidence']*100:.0f}%)"
                    if t_cols[c_idx].button(btn_label, key=f"disambig_{msg_idx}_{c_idx}"):
                        chosen_reply = generate_chatbot_response(opt["intent_label"])
                        st.session_state["chat_history"].append(
                            {
                                "role": "assistant",
                                "content": chosen_reply,
                                "caption": f"Selected intent: {opt['readable_name']} ({opt['intent_label']})",
                                "top3": [],
                                "query": msg.get("query"),
                                "model_name": msg.get("model_name"),
                            }
                        )
                        st.rerun()

            # Thumbs up / down feedback for assistant replies (excluding greeting)
            if msg["role"] == "assistant" and msg.get("query"):
                fb1, fb2, _ = st.columns([1, 1, 6])
                if fb1.button("👍", key=f"up_{msg_idx}", help="Good reply"):
                    save_feedback(
                        msg["query"],
                        msg.get("model_name") or selected_display,
                        1,
                        "Chatbot thumbs up",
                    )
                    st.toast("Feedback saved (Thumbs Up)")
                if fb2.button("👎", key=f"down_{msg_idx}", help="Poor reply"):
                    save_feedback(
                        msg["query"],
                        msg.get("model_name") or selected_display,
                        -1,
                        "Chatbot thumbs down",
                    )
                    st.toast("Feedback saved (Thumbs Down)")

    # Side-by-side 32-bit vs 8-bit live comparison panel (Review 1 demo)
    cmp_data = st.session_state.get("last_compare")
    if compare_mode and cmp_data:
        st.markdown("---")
        st.markdown(f"#### Live 32-bit vs 8-bit Comparison: *\"{cmp_data['query']}\"*")
        col_fp32, col_int8 = st.columns(2)

        for col, key_name, title_key in [
            (col_fp32, "fp32", "fp32_model"),
            (col_int8, "int8", "int8_model"),
        ]:
            r = cmp_data.get(key_name)
            with col:
                st.markdown(f"**{cmp_data[title_key]}**")
                if r is None:
                    st.info("Variant not available.")
                elif r.get("is_live"):
                    st.success(
                        f"Intent: **{r['readable_name']}** | Confidence: **{r['confidence']*100:.1f}%** | Latency: **{r['latency_ms']:.2f} ms**"
                    )
                else:
                    lat_txt = f" | Benchmark p50: {r['latency_ms']:.2f} ms" if r.get("latency_ms") is not None else ""
                    st.warning(f"{r.get('mode', 'demo mode (no model loaded)')} | Keyword: {r['readable_name']}{lat_txt}")
