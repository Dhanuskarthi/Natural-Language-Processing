"""Banking support chatbot tab: small talk, out-of-scope handling, top-3 expander, and Compare toggle."""

from typing import Dict, Any, List, Callable, Optional
import os
import streamlit as st

from selector.route import select
from app.banking_intents import generate_chatbot_response, handle_small_talk
from app.database import save_feedback
from app.inference import (
    MODEL_FILE_MAP,
    LOW_CONFIDENCE_THRESHOLD,
    OUT_OF_SCOPE_THRESHOLD,
)


SAMPLE_QUESTIONS: List[str] = [
    "I lost my card and need to freeze it",
    "My contactless payment is not working",
    "I forgot my app passcode",
]


def _get_available_chatbot_models(registry: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Returns ONNX models that are loaded locally (or all ONNX models in cloud/demo mode)."""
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
    by_name = {m["name"]: m for m in registry}
    return {
        "fp32": by_name.get(f"{prefix}_fp32"),
        "int8": by_name.get(f"{prefix}_int8"),
    }


def render_chatbot_tab(
    registry: List[Dict[str, Any]],
    infer_fn: Callable[[Dict[str, Any], str], Dict[str, Any]],
) -> None:
    """Renders the Banking support chatbot tab."""
    st.subheader("Banking support chatbot")
    st.write("A demo that understands 77 banking questions. It is not a real bank assistant.")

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

    c_sel, c_cmp = st.columns([3, 2])
    with c_sel:
        selected_display = st.selectbox(
            "Model",
            display_names,
            index=default_idx,
            key="chatbot_model_select",
        )
    with c_cmp:
        st.write("")
        compare_mode = st.toggle(
            "Compare 32-bit vs 8-bit",
            value=False,
            key="chatbot_compare_toggle",
        )
        st.caption("Same question, same model family, different number size (32-bit vs 8-bit)")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "last_compare" not in st.session_state:
        st.session_state["last_compare"] = None

    # 3 sample question buttons placed above the chat box
    btn_cols = st.columns(3)
    clicked_sample = None
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        if btn_cols[idx].button(q, key=f"chat_sample_{idx}", width="stretch"):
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
                "disambig_options": [],
                "show_samples": False,
                "all_top3": [],
                "query": active_prompt,
                "model_name": None,
                "is_small_talk": False,
            }
        )

        small_talk_reply = handle_small_talk(active_prompt)
        if small_talk_reply is not None:
            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": small_talk_reply,
                    "caption": "Small talk | Model not called",
                    "disambig_options": [],
                    "show_samples": True,
                    "all_top3": [],
                    "query": active_prompt,
                    "model_name": selected_display,
                    "is_small_talk": True,
                }
            )
            st.session_state["last_compare"] = None
        else:
            typing_placeholder = st.empty()
            typing_placeholder.markdown(
                """
                <div class='typing-indicator' aria-live='polite'>
                    <span class='typing-dot'></span>
                    <span class='typing-dot'></span>
                    <span class='typing-dot'></span>
                    <span>Thinking...</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            res = infer_fn(chosen_model, active_prompt)
            typing_placeholder.empty()
            top3 = res.get("top3", [])

            if res.get("is_live"):
                conf = res["confidence"]
                lat = res["latency_ms"]
                readable = res["readable_name"]

                if conf < OUT_OF_SCOPE_THRESHOLD:
                    reply_text = "I can only help with banking questions."
                    disambig_opts = []
                    show_samples = True
                elif conf < LOW_CONFIDENCE_THRESHOLD:
                    reply_text = "I am not sure about that. Did you mean:"
                    disambig_opts = top3
                    show_samples = False
                else:
                    reply_text = res["reply"]
                    disambig_opts = []
                    show_samples = False

                caption = f"{readable} | {conf * 100:.0f}% sure | {lat:.1f} ms | {selected_display}"
            else:
                if res.get("intent_label") is None:
                    reply_text = "I can only help with banking questions."
                    disambig_opts = []
                    show_samples = True
                    caption = "Demo mode (no model loaded) | No match"
                else:
                    readable = res.get("readable_name", "Unknown")
                    reply_text = res["reply"]
                    disambig_opts = []
                    show_samples = False
                    caption = f"Demo mode (no model loaded) | {readable}"

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": reply_text,
                    "caption": caption,
                    "confidence_pct": round(res["confidence"] * 100.0, 1) if res.get("is_live") else None,
                    "disambig_options": disambig_opts,
                    "show_samples": show_samples,
                    "all_top3": top3,
                    "query": active_prompt,
                    "model_name": selected_display,
                    "is_small_talk": False,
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

    history = st.session_state["chat_history"]
    if not history:
        st.markdown(
            """
            <div class='chat-welcome'>
                <div class='chat-welcome-title'>Ready to help with banking questions</div>
                <p class='chat-welcome-sub'>Click one of the sample questions above or type your own below. Turn on <strong>Compare 32-bit vs 8-bit</strong> to see speed and confidence side by side.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    last_bot_idx = max(
        (i for i, m in enumerate(history) if m["role"] == "assistant" and not m.get("is_small_talk")),
        default=-1,
    )

    for msg_idx, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("confidence_pct") is not None:
                pct = max(0.0, min(100.0, float(msg["confidence_pct"])))
                st.markdown(
                    f"""
                    <div class="conf-bar-wrap" aria-label="Model confidence {pct:.0f}%">
                        <div class="conf-bar-track">
                            <div class="conf-bar-fill" style="--target-width: {pct:.1f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if msg.get("caption"):
                st.caption(msg["caption"])

            # Top-3 disambiguation buttons when confidence < 0.50
            if msg.get("disambig_options"):
                t_cols = st.columns(len(msg["disambig_options"]))
                for c_idx, opt in enumerate(msg["disambig_options"]):
                    btn_label = f"{opt['readable_name']} ({opt['confidence']*100:.0f}%)"
                    if t_cols[c_idx].button(btn_label, key=f"disambig_{msg_idx}_{c_idx}"):
                        chosen_reply = generate_chatbot_response(opt["intent_label"])
                        st.session_state["chat_history"].append(
                            {
                                "role": "assistant",
                                "content": chosen_reply,
                                "caption": f"{opt['readable_name']} | Selected by user",
                                "disambig_options": [],
                                "show_samples": False,
                                "all_top3": [],
                                "query": msg.get("query"),
                                "model_name": msg.get("model_name"),
                                "is_small_talk": False,
                            }
                        )
                        st.rerun()

            # Sample question buttons for small talk or out-of-scope (< 0.20)
            if msg.get("show_samples"):
                s_cols = st.columns(len(SAMPLE_QUESTIONS))
                for s_idx, sq in enumerate(SAMPLE_QUESTIONS):
                    if s_cols[s_idx].button(sq, key=f"oos_sample_{msg_idx}_{s_idx}"):
                        res_sq = infer_fn(chosen_model, sq)
                        st.session_state["chat_history"].append(
                            {
                                "role": "user",
                                "content": sq,
                                "caption": None,
                                "disambig_options": [],
                                "show_samples": False,
                                "all_top3": [],
                                "query": sq,
                                "model_name": None,
                                "is_small_talk": False,
                            }
                        )
                        cap = (
                            f"{res_sq['readable_name']} | {res_sq['confidence']*100:.0f}% sure | {res_sq['latency_ms']:.1f} ms | {selected_display}"
                            if res_sq.get("is_live")
                            else f"Demo mode (no model loaded) | {res_sq.get('readable_name', '')}"
                        )
                        st.session_state["chat_history"].append(
                            {
                                "role": "assistant",
                                "content": res_sq["reply"],
                                "caption": cap,
                                "disambig_options": [],
                                "show_samples": False,
                                "all_top3": res_sq.get("top3", []),
                                "query": sq,
                                "model_name": selected_display,
                                "is_small_talk": False,
                            }
                        )
                        st.rerun()

            # Quick-reply chips for top-3 alternative intents after each answer
            if msg.get("all_top3"):
                with st.expander("Other possible meanings (click to switch)", expanded=False):
                    chip_cols = st.columns(len(msg["all_top3"]))
                    for c_idx, opt in enumerate(msg["all_top3"]):
                        chip_label = f"{opt['readable_name']} ({opt['confidence'] * 100:.0f}%)"
                        if chip_cols[c_idx].button(chip_label, key=f"alt_chip_{msg_idx}_{c_idx}", width="stretch"):
                            chosen_reply = generate_chatbot_response(opt["intent_label"])
                            st.session_state["chat_history"].append(
                                {
                                    "role": "assistant",
                                    "content": chosen_reply,
                                    "caption": f"{opt['readable_name']} | Selected from alternatives",
                                    "confidence_pct": round(opt["confidence"] * 100.0, 1),
                                    "disambig_options": [],
                                    "show_samples": False,
                                    "all_top3": [],
                                    "query": msg.get("query"),
                                    "model_name": msg.get("model_name"),
                                    "is_small_talk": False,
                                }
                            )
                            st.rerun()

            # Helpful / Not helpful + Copy answer on the latest bot reply
            if msg_idx == last_bot_idx and msg.get("query"):
                fb1, fb2, fb3, _ = st.columns([1.3, 1.5, 1.5, 3.7])
                if fb1.button("Helpful", key=f"up_{msg_idx}", width="stretch"):
                    save_feedback(
                        msg["query"],
                        msg.get("model_name") or selected_display,
                        1,
                        "Chatbot helpful",
                    )
                    st.toast("Saved helpful feedback")
                if fb2.button("Not helpful", key=f"down_{msg_idx}", width="stretch"):
                    save_feedback(
                        msg["query"],
                        msg.get("model_name") or selected_display,
                        -1,
                        "Chatbot not helpful",
                    )
                    st.toast("Saved not helpful feedback")
                if fb3.button("Copy answer", key=f"copy_{msg_idx}", width="stretch"):
                    st.session_state[f"show_copy_{msg_idx}"] = not st.session_state.get(f"show_copy_{msg_idx}", False)
                if st.session_state.get(f"show_copy_{msg_idx}"):
                    st.code(msg["content"], language=None)

    # Side-by-side 32-bit vs 8-bit comparison panel
    cmp_data = st.session_state.get("last_compare")
    if compare_mode and cmp_data:
        st.markdown("---")
        st.markdown("#### 32-bit vs 8-bit on your last question")
        col_fp32, col_int8 = st.columns(2)
        for col, key_name, title_key in [
            (col_fp32, "fp32", "fp32_model"),
            (col_int8, "int8", "int8_model"),
        ]:
            r = cmp_data.get(key_name)
            with col:
                st.markdown(f"**{cmp_data[title_key]}**")
                if r is None:
                    st.info("Not available.")
                elif r.get("is_live"):
                    st.success(
                        f"Intent: **{r['readable_name']}** | Confidence: **{r['confidence']*100:.0f}%** | Latency: **{r['latency_ms']:.1f} ms**"
                    )
                else:
                    st.warning(f"Demo mode (no model loaded) | {r['readable_name']}")

    # Clear chat at the bottom, shown only when there are messages
    if history:
        if st.button("Clear chat", key="clear_chat_bottom"):
            st.session_state["chat_history"] = []
            st.session_state["last_compare"] = None
            st.rerun()
