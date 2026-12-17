"""Inference module for loading the trained CNN model and predicting plant diseases."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from utils.helpers import (
    CLASS_NAMES_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    MODEL_PATH,
    get_disease_guidance,
    load_class_names,
    parse_plantvillage_label,
)
from utils.preprocessing import DEFAULT_IMAGE_SIZE, preprocess_image


class ModelUnavailableError(RuntimeError):
    """Raised when the trained CNN model or class mapping cannot be loaded."""


def is_model_available(
    model_path: Path | str = MODEL_PATH,
    class_names_path: Path | str = CLASS_NAMES_PATH,
) -> bool:
    """Check whether both the trained model artifact and class names JSON exist."""
    return Path(model_path).is_file() and Path(class_names_path).is_file()


def load_trained_model(
    model_path: Path | str = MODEL_PATH,
    class_names_path: Path | str = CLASS_NAMES_PATH,
) -> tuple[Any, list[str]]:
    """
    Load the trained Keras model and its corresponding class names list.

    Raises:
        ModelUnavailableError: If either file is missing or fails to load.
    """
    m_path = Path(model_path)
    c_path = Path(class_names_path)

    if not m_path.is_file():
        raise ModelUnavailableError(
            f"Trained model file not found at '{m_path}'. "
            "Please train the model using 'python models/train_model.py' before running inference."
        )
    if not c_path.is_file():
        raise ModelUnavailableError(
            f"Class names file not found at '{c_path}'. "
            "Ensure training saved class_names.json alongside the model."
        )

    class_names = load_class_names(c_path)
    if not class_names:
        raise ModelUnavailableError(f"Class names file '{c_path}' is empty or invalid.")

    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(str(m_path))
    except Exception as exc:
        raise ModelUnavailableError(f"Failed to load TensorFlow/Keras model: {exc}") from exc

    return model, class_names


def predict_leaf_disease(
    image: Image.Image,
    model: Any,
    class_names: list[str],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> dict[str, Any]:
    """
    Run genuine CNN inference on a validated PIL leaf image.

    Does not fabricate predictions or hardcoded confidence values.
    """
    if model is None:
        raise ModelUnavailableError("No loaded model was provided for prediction.")
    if not class_names:
        raise ModelUnavailableError("Class names list is empty.")

    input_tensor = preprocess_image(image, target_size=target_size, add_batch_dim=True)
    raw_probs = model.predict(input_tensor, verbose=0)
    probs = np.asarray(raw_probs[0], dtype=np.float64)

    if probs.shape[0] != len(class_names):
        raise ValueError(
            f"Model output size ({probs.shape[0]}) does not match number of class names ({len(class_names)})."
        )

    top_idx = int(np.argmax(probs))
    confidence_pct = float(probs[top_idx] * 100.0)
    raw_label = class_names[top_idx]
    parsed = parse_plantvillage_label(raw_label)

    is_uncertain = confidence_pct < float(confidence_threshold)
    effective_status = "Uncertain" if is_uncertain else parsed["health_status"]
    guidance = get_disease_guidance(parsed["disease_name"])

    # Top 3 predictions for transparent model inspection
    top_indices = np.argsort(probs)[::-1][:3]
    top_predictions = [
        {
            "raw_label": class_names[int(i)],
            "plant_name": parse_plantvillage_label(class_names[int(i)])["plant_name"],
            "disease_name": parse_plantvillage_label(class_names[int(i)])["disease_name"],
            "confidence": round(float(probs[int(i)] * 100.0), 2),
        }
        for i in top_indices
    ]

    return {
        "raw_class_name": raw_label,
        "plant_name": parsed["plant_name"],
        "predicted_disease": parsed["disease_name"],
        "confidence": round(confidence_pct, 2),
        "health_status": effective_status,
        "base_health_status": parsed["health_status"],
        "is_uncertain": is_uncertain,
        "confidence_threshold": float(confidence_threshold),
        "description": guidance["description"],
        "guidance": guidance["guidance"],
        "top_predictions": top_predictions,
    }
