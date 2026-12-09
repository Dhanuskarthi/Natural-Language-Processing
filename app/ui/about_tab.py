"""About, Known Limitations, and SQLite Feedback Summary tab."""

import pandas as pd
import streamlit as st
from app.database import get_feedback_records, save_feedback


def render_about_tab(active_query: str, recommended_model: str) -> None:
    """Renders project overview, known limitations, and SQLite feedback summary."""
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
            - **DistilBERT INT8 vs Student INT8**: DistilBERT 8-bit (91.33%) beats Student 4-layer 8-bit (89.90%) at nearly identical p95 speed (`21.18 ms` vs `21.57 ms`).
            - **Selector Evaluation**: Expected labels in `tests/evaluate_selector.py` are rule-based checks, not an independent blind benchmark.
            """
        )

    with col_right:
        st.subheader("Rate Recommendation")
        if recommended_model:
            st.write(f"Current #1 model: **{recommended_model}**")
            rating_choice = st.radio(
                "Was this recommendation helpful?",
                ["Thumbs Up", "Thumbs Down"],
                horizontal=True,
            )
            comment = st.text_input("Optional note:", key="about_feedback_note")
            if st.button("Save Feedback", key="save_feedback_btn"):
                val = 1 if rating_choice == "Thumbs Up" else -1
                rec_id = save_feedback(active_query, recommended_model, val, comment)
                st.success(f"Saved feedback record #{rec_id}.")
        else:
            st.info("Run a matching query in the Recommend tab to rate a model.")

    st.markdown("---")
    st.subheader("Feedback Summary (SQLite)")
    records = get_feedback_records(limit=50)
    if records:
        pos = sum(1 for r in records if "Positive" in r["rating"])
        neg = len(records) - pos
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Feedback", len(records))
        m2.metric("Thumbs Up", pos)
        m3.metric("Thumbs Down", neg)
        st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
    else:
        st.info("No feedback saved yet.")
