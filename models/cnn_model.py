"""Convolutional Neural Network (CNN) architecture for plant disease classification."""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn_model(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    learning_rate: float = 1e-3,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """
    Build and compile a custom Convolutional Neural Network (CNN) for PlantVillage classification.

    Note:
        Input images are expected to be normalized float32 tensors in [0.0, 1.0].
        Data augmentation layers are active strictly during training (training=True).
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2 for classification, got {num_classes}.")

    inputs = layers.Input(shape=input_shape, name="leaf_image_input")
    x = inputs

    if use_augmentation:
        data_augmentation = tf.keras.Sequential(
            [
                layers.RandomFlip("horizontal_and_vertical"),
                layers.RandomRotation(0.15),
                layers.RandomZoom(0.1),
                layers.RandomContrast(0.1),
            ],
            name="training_augmentation",
        )
        x = data_augmentation(x)

    # Convolutional Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1_1")(x)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    # Convolutional Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    # Convolutional Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3_1")(x)
    x = layers.BatchNormalization(name="bn3_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)

    # Convolutional Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="conv4_1")(x)
    x = layers.BatchNormalization(name="bn4_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool4")(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(256, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.4, name="dropout_1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="disease_probabilities")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="AgriGuard_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
