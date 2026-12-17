"""Image preprocessing pipeline for AgriGuard AI CNN model."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image

DEFAULT_IMAGE_SIZE: Tuple[int, int] = (96, 96)


def preprocess_image(
    image: Image.Image,
    target_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    add_batch_dim: bool = True,
) -> np.ndarray:
    """
    Convert a PIL Image to a normalized float32 NumPy tensor suitable for the CNN.

    Steps:
        1. Ensure 3-channel RGB mode.
        2. Resize to consistent target_size (default 224x224) using bilinear resampling.
        3. Scale pixel values from [0, 255] to [0.0, 1.0].
        4. Optionally add batch dimension -> shape (1, H, W, 3).
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"Expected PIL.Image.Image, received {type(image).__name__}.")

    rgb_image = image.convert("RGB")
    resized = rgb_image.resize(target_size, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Unexpected preprocessed image shape: {array.shape}")

    if add_batch_dim:
        array = np.expand_dims(array, axis=0)

    return array
