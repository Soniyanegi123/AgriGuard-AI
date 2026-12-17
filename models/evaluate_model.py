"""Standalone evaluation script for the trained AgriGuard AI CNN model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.train_model import make_tf_dataset
from utils.helpers import CLASS_NAMES_PATH, METRICS_PATH, MODEL_PATH, TRAINED_MODEL_DIR


def evaluate() -> None:
    """Evaluate the saved model on the held-out test split generated during training."""
    split_manifest_path = TRAINED_MODEL_DIR / "test_split.json"
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run models/train_model.py first.")
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Class names file not found at {CLASS_NAMES_PATH}.")
    if not split_manifest_path.exists():
        raise FileNotFoundError(
            f"Test split manifest not found at {split_manifest_path}. "
            "Run models/train_model.py to generate the disjoint train/val/test split."
        )

    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    split_data = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    x_test = split_data["file_paths"]
    y_test = split_data["labels"]

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    image_size = int(metrics.get("image_size", 224))

    model = tf.keras.models.load_model(MODEL_PATH)
    test_ds = make_tf_dataset(x_test, y_test, (image_size, image_size), batch_size=32, shuffle=False)

    loss, accuracy = model.evaluate(test_ds, verbose=1)
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    report_text = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    report_path = TRAINED_MODEL_DIR / "evaluation_report.txt"
    report_path.write_text(
        f"AgriGuard AI - Held-out Test Set Evaluation\n"
        f"Test Samples: {len(y_test)}\n"
        f"Test Loss: {loss:.4f}\n"
        f"Test Accuracy: {accuracy * 100:.2f}%\n\n"
        f"{report_text}\n",
        encoding="utf-8",
    )

    print(f"[INFO] Test Loss: {loss:.4f}")
    print(f"[INFO] Test Accuracy: {accuracy * 100:.2f}%")
    print(f"[INFO] Detailed classification report saved to: {report_path}")


if __name__ == "__main__":
    evaluate()
