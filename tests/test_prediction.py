import numpy as np
import pytest
from PIL import Image

from models.predict import ModelUnavailableError, is_model_available, load_trained_model, predict_leaf_disease


class DummyModel:
    def predict(self, x, verbose=0):
        return np.array([[0.15, 0.85]], dtype=np.float32)


def test_predict_leaf_disease_output_format() -> None:
    img = Image.new("RGB", (224, 224), color=(34, 139, 34))
    classes = ["Tomato___healthy", "Tomato___Early_blight"]

    result = predict_leaf_disease(img, DummyModel(), classes, confidence_threshold=65.0)
    assert result["plant_name"] == "Tomato"
    assert result["predicted_disease"] == "Early Blight"
    assert result["confidence"] == 85.0
    assert result["health_status"] == "Disease Detected"
    assert result["is_uncertain"] is False
    assert len(result["top_predictions"]) == 2


def test_missing_model_raises_unavailable_error(tmp_path) -> None:
    missing_model = tmp_path / "missing.keras"
    missing_classes = tmp_path / "missing_classes.json"
    assert is_model_available(missing_model, missing_classes) is False
    with pytest.raises(ModelUnavailableError):
        load_trained_model(missing_model, missing_classes)
