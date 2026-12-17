"""Training script for the AgriGuard AI CNN model using the PlantVillage dataset.

Prevents data leakage by performing a deterministic, stratified split of image file paths
into disjoint train (70%), validation (15%), and test (15%) sets before any augmentation or training.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_model import build_cnn_model
from utils.helpers import CLASS_NAMES_PATH, METRICS_PATH, MODEL_PATH, TRAINED_MODEL_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect_dataset_paths(data_dir: Path) -> tuple[list[str], list[int], list[str]]:
    """Collect image file paths and integer class labels from class subdirectories."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}\n"
            "Please download and extract the PlantVillage dataset into data/plantvillage/ "
            "(see data/README.md for instructions)."
        )

    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])
    if len(class_dirs) < 2:
        raise ValueError(
            f"Expected at least 2 class subdirectories in {data_dir}, found {len(class_dirs)}."
        )

    class_names = [d.name for d in class_dirs]
    file_paths: list[str] = []
    labels: list[int] = []

    for label_idx, class_dir in enumerate(class_dirs):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                file_paths.append(str(path))
                labels.append(label_idx)

    if not file_paths:
        raise ValueError(f"No valid JPG/JPEG/PNG images found inside {data_dir}.")

    class_counts = {name: labels.count(index) for index, name in enumerate(class_names)}
    too_small = {name: count for name, count in class_counts.items() if count < 5}
    if too_small:
        details = ", ".join(f"{name}: {count}" for name, count in too_small.items())
        raise ValueError(
            "Each class needs at least 5 images for the stratified train/validation/test split. "
            f"Classes with too few images: {details}"
        )

    return file_paths, labels, class_names


def make_tf_dataset(
    file_paths: list[str],
    labels: list[int],
    image_size: tuple[int, int],
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a tf.data.Dataset pipeline with consistent resizing and [0, 1] normalization."""
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(file_paths), seed=seed, reshuffle_each_iteration=True)

    def _load_and_preprocess(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, image_size, method=tf.image.ResizeMethod.BILINEAR)
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    ds = ds.map(_load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def train(
    data_dir: Path,
    epochs: int = 15,
    batch_size: int = 32,
    image_size: int = 224,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> None:
    """Train the CNN model, evaluate on the held-out test set, and save all artifacts."""
    tf.keras.utils.set_random_seed(seed)

    print(f"[INFO] Scanning dataset directory: {data_dir}")
    file_paths, labels, class_names = collect_dataset_paths(data_dir)
    print(f"[INFO] Found {len(file_paths)} images across {len(class_names)} classes.")

    # Stratified split: 70% train, 15% validation, 15% test (prevents data leakage)
    x_train, x_temp, y_train, y_temp = train_test_split(
        file_paths, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    print(
        f"[INFO] Stratified split complete -> "
        f"Train: {len(x_train)}, Val: {len(x_val)}, Test: {len(x_test)}"
    )

    # Save exact test split manifest for reproducible standalone evaluation
    TRAINED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    split_manifest_path = TRAINED_MODEL_DIR / "test_split.json"
    split_manifest_path.write_text(
        json.dumps({"file_paths": x_test, "labels": y_test}, indent=2),
        encoding="utf-8",
    )

    img_hw = (image_size, image_size)
    train_ds = make_tf_dataset(x_train, y_train, img_hw, batch_size, shuffle=True, seed=seed)
    val_ds = make_tf_dataset(x_val, y_val, img_hw, batch_size, shuffle=False)
    test_ds = make_tf_dataset(x_test, y_test, img_hw, batch_size, shuffle=False)

    model = build_cnn_model(
        num_classes=len(class_names),
        input_shape=(image_size, image_size, 3),
        learning_rate=learning_rate,
        use_augmentation=True,
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
    ]

    print(f"[INFO] Starting training for up to {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # Save final best model explicitly if checkpoint didn't trigger
    model.save(MODEL_PATH)
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    print("[INFO] Evaluating on held-out test set...")
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

    metrics = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_dir": str(data_dir),
        "num_classes": len(class_names),
        "image_size": image_size,
        "epochs_completed": len(history.history.get("loss", [])),
        "batch_size": batch_size,
        "train_samples": len(x_train),
        "val_samples": len(x_val),
        "test_samples": len(x_test),
        "final_train_accuracy": round(float(history.history["accuracy"][-1]) * 100, 2),
        "final_val_accuracy": round(float(history.history["val_accuracy"][-1]) * 100, 2),
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_accuracy) * 100, 2),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("[INFO] Training complete!")
    print(f"[INFO] Model saved to: {MODEL_PATH}")
    print(f"[INFO] Class names saved to: {CLASS_NAMES_PATH}")
    print(f"[INFO] Evaluation metrics saved to: {METRICS_PATH}")
    print(f"[INFO] Held-out Test Accuracy: {metrics['test_accuracy']:.2f}% | Loss: {metrics['test_loss']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AgriGuard AI CNN on PlantVillage dataset.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "plantvillage",
        help="Path to PlantVillage class-folder root directory.",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Maximum training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--image_size", type=int, default=224, help="Input image height/width.")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splitting.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
