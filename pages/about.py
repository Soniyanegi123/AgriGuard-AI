"""About module for AgriGuard AI."""

from __future__ import annotations

import streamlit as st

from utils.helpers import load_model_metrics


def render(class_names: list[str]) -> None:
    st.header("About AgriGuard AI")

    st.markdown(
        """
        <div class="ag-card">
            <h3 style="margin-top:0; color:#1B4332;">AI-Powered Plant Disease Detection and Plant Health Assessment System</h3>
            <p>
                <strong>Tagline:</strong> Detect Early. Protect Crops. Improve Agriculture.
            </p>
            <p>
                AgriGuard AI is a final-year BCA (Artificial Intelligence &amp; Data Science) major project
                designed to demonstrate end-to-end applied deep learning for agriculture using a
                Convolutional Neural Network (CNN), Streamlit, and SQLite.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Machine Learning & CNN Methodology")
        st.write(
            "The model is a 4-block custom Convolutional Neural Network built with TensorFlow/Keras:\n"
            "- **Input:** 224 x 224 x 3 RGB image normalized to [0.0, 1.0].\n"
            "- **Training Augmentation:** Random horizontal/vertical flip, rotation, zoom, and contrast.\n"
            "- **Feature Extractor:** Four Conv2D + BatchNormalization + MaxPooling2D blocks (32, 64, 128, 256 filters).\n"
            "- **Classifier Head:** GlobalAveragePooling2D, Dense(256, ReLU), Dropout(0.4), and Softmax output.\n"
            "- **Data Split:** Deterministic stratified 70% train / 15% validation / 15% test split to prevent data leakage."
        )

    with col2:
        st.subheader("Actual Model Metrics")
        metrics = load_model_metrics()
        if metrics:
            st.json(metrics)
        else:
            st.info(
                "No evaluation metrics file (`trained_model/metrics.json`) found yet. "
                "Metrics are written automatically after running `python models/train_model.py`."
            )

    st.subheader("Dataset Information & Limitations")
    st.write(
        "- **Dataset:** PlantVillage dataset (originally published by Hughes & Salathé, 2015, CC0 Public Domain).\n"
        "- **Limitations:** PlantVillage images were largely captured under controlled laboratory lighting with uniform "
        "backgrounds and single centered leaves. Real-world field images with complex backgrounds, multiple leaves, "
        "shadows, or unfamiliar crop species may produce lower confidence or misclassifications. "
        "AgriGuard AI is an educational decision-support tool, not a replacement for professional agronomists."
    )

    st.subheader("Technology Stack")
    st.write(
        "- **Language:** Python 3.11\n"
        "- **Frontend:** Streamlit\n"
        "- **Deep Learning:** TensorFlow / Keras\n"
        "- **Image & Data Processing:** Pillow, NumPy, Pandas, scikit-learn\n"
        "- **Visualization:** Plotly\n"
        "- **Database:** SQLite"
    )

    st.subheader("Future Scope")
    st.write(
        "- Expanding training data with real-world field images (e.g., PlantDoc).\n"
        "- Exploring transfer learning backbones (such as MobileNetV2 or EfficientNet).\n"
        "- Adding multilingual guidance and offline mobile deployment via TensorFlow Lite."
    )

    st.subheader("License & Attribution")
    st.write(
        "Project source code is structured for academic and educational use under the MIT License. "
        "Dataset attribution belongs to the PlantVillage project authors (Hughes & Salathé, 2015)."
    )
    if class_names:
        with st.expander(f"View Supported Classes ({len(class_names)})"):
            st.write(class_names)
