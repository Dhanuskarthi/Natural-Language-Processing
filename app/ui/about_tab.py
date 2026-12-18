"""About, Known Limitations, SQLite Feedback Summary, and 20-sample Evaluate mini tool."""

from typing import Dict, Any, List, Callable, Optional
import json
import os
import pandas as pd
import streamlit as st
from app.database import get_feedback_records, save_feedback
from app.inference import MODEL_FILE_MAP


def render_about_tab(
    active_query: str,
    recommended_model: str,
    registry: Optional[List[Dict[str, Any]]] = None,
    infer_fn: Optional[Callable[[Dict[str, Any], str], Dict[str, Any]]] = None,
) -> None:
    """Renders project overview, known limitations, 20-question Evaluate tool, and feedback."""
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("About CompressRoute")
        st.write(
            "CompressRoute compares 32-bit (FP32) and 8-bit (INT8) transformer models on Banking77 intent classification "
            "(77 intents, 3,080 test samples) and recommends the best model for your speed, size, and hardware limits."
        )

        st.subheader("Known Limitations")
        st.markdown(
            """
            - **Single Laptop CPU**: All latencies were measured on one laptop CPU (`AMD Ryzen 3 7320U`, 4 threads).
            - **Noisy Latency**: Single-run latency has normal CPU jitter (for example, `21.18 ms` vs `21.57 ms` p95).
            - **Unequal Training Epochs**: Teacher BERT and DistilBERT trained for 6 epochs, while the 4-layer Student trained for 4 epochs.
            - **DistilBERT INT8 vs Student INT8**: DistilBERT 8-bit (91.33%) beats Student 4-layer 8-bit (89.90%) at nearly identical speed.
            - **Selector Evaluation**: Expected labels in `tests/evaluate_selector.py` were written after inspecting results, not as a blind benchmark.
            """
        )

    with col_right:
        st.subheader("Rate Recommendation")
        if recommended_model:
            st.write(f"Current best match: **{recommended_model}**")
            rating_choice = st.radio(
                "Was this recommendation helpful?",
                ["Thumbs up", "Thumbs down"],
                horizontal=True,
            )
            comment = st.text_input("Optional note:", key="about_feedback_note")
            if st.button("Save Feedback", key="save_feedback_btn"):
                val = 1 if rating_choice == "Thumbs up" else -1
                rec_id = save_feedback(active_query, recommended_model, val, comment)
                st.success(f"Saved feedback record #{rec_id}.")
        else:
            st.info("Open Find a model to rate a recommendation.")

    st.markdown("---")
    st.subheader("Feedback Summary (SQLite)")
    records = get_feedback_records(limit=50)
    pos = sum(1 for r in records if "Positive" in r["rating"])
    neg = len(records) - pos
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Feedback", len(records))
    m2.metric("Thumbs Up", pos)
    m3.metric("Thumbs Down", neg)
    if records:
        st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)

    # 20-question mini Evaluate feature
    if registry and infer_fn and os.path.exists("tests/chat_samples.json"):
        st.markdown("---")
        st.subheader("Quick Chatbot Evaluation (20 Real Banking77 Samples)")
        onnx_models = [m for m in registry if m["name"] in MODEL_FILE_MAP]
        by_name = {m["display_name"]: m for m in onnx_models}
        eval_choice = st.selectbox(
            "Model to evaluate",
            list(by_name.keys()),
            key="about_eval_model",
        )
        if st.button("Evaluate", key="about_eval_btn"):
            with open("tests/chat_samples.json", "r", encoding="utf-8") as f:
                samples = json.load(f)
            chosen = by_name[eval_choice]
            correct = 0
            latencies = []
            demo_hit = False
            with st.spinner("Running 20 Banking77 test questions..."):
                for item in samples:
                    res = infer_fn(chosen, item["text"])
                    if not res.get("is_live"):
                        demo_hit = True
                        break
                    latencies.append(res["latency_ms"])
                    if res["intent_label"] == item["expected_intent"]:
                        correct += 1
            if demo_hit:
                st.warning("Not available in demo mode")
            else:
                acc = (correct / len(samples)) * 100.0
                avg_lat = sum(latencies) / max(len(latencies), 1)
                e1, e2 = st.columns(2)
                e1.metric("20-Sample Accuracy", f"{acc:.1f}% ({correct}/{len(samples)})")
                e2.metric("Average Latency", f"{avg_lat:.1f} ms")
