"""Home / Dashboard module for AgriGuard AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import DatabaseError, get_predictions, get_summary_stats


def render(model_loaded: bool, class_names: list[str]) -> None:
    st.markdown(
        """
        <div class="ag-banner">
            <h1>AgriGuard AI</h1>
            <p>AI-Powered Plant Disease Detection and Plant Health Assessment System —
            Detect Early. Protect Crops. Improve Agriculture.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        stats = get_summary_stats()
        recent_records = get_predictions(limit=5)
    except DatabaseError as exc:
        st.error(f"Unable to load dashboard statistics: {exc}")
        stats = {
            "total_predictions": 0,
            "healthy_count": 0,
            "disease_count": 0,
            "uncertain_count": 0,
            "avg_confidence": 0.0,
        }
        recent_records = []

    st.subheader("Project Overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Predictions", stats["total_predictions"])
    k2.metric("Supported Classes", len(class_names))
    k3.metric("Healthy Detections", stats["healthy_count"])
    k4.metric("Diseases Detected", stats["disease_count"])

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### Project Objective")
        st.write(
            "AgriGuard AI is an educational plant-health assessment application. "
            "It validates a leaf image, preprocesses it, and uses a trained CNN "
            "to estimate the plant condition. Successful predictions are saved "
            "in a local SQLite database for history and analytics."
        )
        st.markdown("### How the System Works")
        st.markdown(
            "1. **Upload:** Select a clear JPG, JPEG, or PNG leaf image.\n"
            "2. **Validate:** The image is checked and converted to RGB.\n"
            "3. **Preprocess:** It is resized to 224 × 224 and normalized.\n"
            "4. **Predict:** The trained CNN calculates class probabilities.\n"
            "5. **Save:** The result is stored in SQLite and shown in history."
        )
        if st.button("Go to Disease Detection", type="primary"):
            st.session_state["nav_page"] = "Disease Detection"
            st.rerun()

    with right:
        st.markdown("### System Status")
        if model_loaded:
            st.success(f"CNN model loaded successfully ({len(class_names)} supported classes).")
        else:
            st.warning(
                "The trained CNN model is not available yet. The application and "
                "database are running, but image predictions remain disabled until "
                "the model is trained."
            )
            st.code(
                "python models/train_model.py --data_dir data/plantvillage --epochs 15 --batch_size 32",
                language="powershell",
            )
        st.metric("Average Logged Confidence", f'{stats["avg_confidence"]:.2f}%')
        st.metric("Uncertain Predictions", stats["uncertain_count"])

    st.subheader("Recent Prediction Activity")
    if recent_records:
        df = pd.DataFrame(recent_records)[
            ["id", "created_at", "plant_name", "predicted_disease",
             "confidence", "health_status", "image_filename"]
        ]
        df.columns = [
            "ID", "Date & Time", "Plant", "Predicted Condition",
            "Confidence (%)", "Status", "Image File"
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "No prediction records yet. Once a trained model is available, "
            "analyze a leaf image from Disease Detection to populate this section."
        )
