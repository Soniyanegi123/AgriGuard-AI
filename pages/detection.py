"""Disease Detection and Prediction Results module for AgriGuard AI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from database.db import DatabaseError, save_prediction
from models.predict import ModelUnavailableError, predict_leaf_disease
from utils.image_validation import ImageValidationError, validate_image_file


def _render_status_badge(status: str) -> str:
    if status == "Healthy":
        return '<span class="ag-badge-healthy">Healthy</span>'
    if status == "Disease Detected":
        return '<span class="ag-badge-disease">Disease Detected</span>'
    return '<span class="ag-badge-uncertain">Uncertain Result</span>'


def render(
    model: Any,
    class_names: list[str],
    model_error: str | None,
    confidence_threshold: float,
) -> None:
    st.header("Plant Disease Detection")
    st.write("Upload a clear JPG, JPEG, or PNG image of a plant leaf for CNN-based health assessment.")

    if model is None:
        st.warning(model_error or "Trained CNN model is unavailable.")
        st.code(
            "# Train the model on Windows PowerShell after placing PlantVillage in data/plantvillage/\n"
            "python models/train_model.py --data_dir data/plantvillage --epochs 15",
            language="powershell",
        )

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"],
        help="Maximum file size: 10 MB. Images are not stored permanently on disk.",
    )

    if uploaded_file is None:
        st.info("Select a leaf image above to validate, preview, and analyze it.")
        return

    try:
        pil_image, metadata = validate_image_file(uploaded_file, filename=uploaded_file.name)
    except ImageValidationError as exc:
        st.error(f"Invalid image upload: {exc}")
        return

    col_preview, col_meta = st.columns([2, 1])
    with col_preview:
        st.image(pil_image, caption=f"Uploaded Preview: {metadata['filename']}", use_column_width=True)
    with col_meta:
        st.markdown('<div class="ag-card">', unsafe_allow_html=True)
        st.markdown("**Image Information**")
        st.write(f"- **Filename:** {metadata['filename']}")
        st.write(f"- **Format:** {metadata['format']}")
        st.write(f"- **Resolution:** {metadata['width']} x {metadata['height']} px")
        st.write(f"- **File Size:** {metadata['size_kb']:.2f} KB")
        st.write(f"- **Color Mode:** {metadata['mode']}")
        st.markdown("</div>", unsafe_allow_html=True)

        analyze_clicked = st.button(
            "Analyze Leaf Image",
            type="primary",
            use_container_width=True,
            disabled=(model is None),
        )

    if analyze_clicked and model is not None:
        with st.spinner("Running CNN inference..."):
            try:
                result = predict_leaf_disease(
                    image=pil_image,
                    model=model,
                    class_names=class_names,
                    confidence_threshold=confidence_threshold,
                )
            except (ModelUnavailableError, ValueError) as exc:
                st.error(f"Prediction failed: {exc}")
                return

        try:
            record_id = save_prediction(
                image_filename=metadata["filename"],
                plant_name=result["plant_name"],
                predicted_disease=result["predicted_disease"],
                confidence=result["confidence"],
                health_status=result["health_status"],
                is_uncertain=result["is_uncertain"],
                raw_class_name=result["raw_class_name"],
            )
            st.toast(f"Prediction saved to history (Record #{record_id}).")
        except DatabaseError as exc:
            st.warning(f"Prediction succeeded, but failed to save to SQLite history: {exc}")

        st.divider()
        st.subheader("Prediction Results")

        if result["is_uncertain"]:
            st.warning(
                f"Low confidence prediction ({result['confidence']:.2f}% < "
                f"{result['confidence_threshold']:.0f}% threshold). "
                "Do not treat this result as a confirmed diagnosis. Try uploading a clearer, "
                "well-lit image of a single leaf or consult a local agronomist."
            )

        res_left, res_right = st.columns([1, 2])
        with res_left:
            st.image(pil_image, caption="Analyzed Leaf", use_column_width=True)
        with res_right:
            st.markdown(
                f"""
                <div class="ag-card">
                    <div style="margin-bottom:0.75rem;">{_render_status_badge(result['health_status'])}</div>
                    <p style="margin:0.35rem 0;"><strong>Plant Species:</strong> {result['plant_name']}</p>
                    <p style="margin:0.35rem 0;"><strong>Predicted Disease:</strong> {result['predicted_disease']}</p>
                    <p style="margin:0.35rem 0;"><strong>Model Confidence:</strong> {result['confidence']:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(result["confidence"] / 100.0, 0.0), 1.0))

            st.markdown("**Disease Information & General Guidance**")
            st.write(result["description"])
            st.info(result["guidance"])

        if result.get("top_predictions"):
            st.markdown("**Top 3 Class Probabilities**")
            top_df = pd.DataFrame(result["top_predictions"])[
                ["plant_name", "disease_name", "confidence"]
            ]
            top_df.columns = ["Plant", "Condition", "Confidence (%)"]
            st.dataframe(top_df, use_container_width=True, hide_index=True)
