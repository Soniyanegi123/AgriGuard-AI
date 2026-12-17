from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from utils.image_validation import ImageValidationError, validate_image_file
from utils.preprocessing import preprocess_image


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (128, 128)) -> BytesIO:
    buf = BytesIO()
    Image.new("RGB", size, color=(50, 140, 60)).save(buf, format=fmt)
    buf.seek(0)
    return buf


def test_validate_image_file_valid() -> None:
    buf = _make_image_bytes("PNG", (128, 128))
    img, meta = validate_image_file(buf, filename="sample.png")
    assert img.mode == "RGB"
    assert meta["format"] == "PNG"
    assert meta["width"] == 128


def test_validate_image_file_rejects_bad_extension() -> None:
    with pytest.raises(ImageValidationError):
        validate_image_file(BytesIO(b"fake"), filename="notes.txt")


def test_preprocess_image_shape_and_range() -> None:
    img = Image.new("RGB", (300, 200), color=(255, 0, 128))
    tensor = preprocess_image(img, target_size=(224, 224), add_batch_dim=True)
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
