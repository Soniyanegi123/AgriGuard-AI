"""Uploaded leaf image validation utilities."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Tuple

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_IMAGE_DIMENSION = 32


class ImageValidationError(ValueError):
    """Raised when an uploaded image file is invalid or unsupported."""


def validate_image_file(
    file_obj: Any,
    filename: str | None = None
) -> Tuple[Image.Image, dict[str, Any]]:
    """
    Validate an uploaded image file.

    Supports JPG, JPEG, PNG, and WEBP.

    Returns:
        A tuple of (RGB PIL.Image, metadata dict).
    """
    raw_bytes: bytes
    resolved_name = filename or getattr(file_obj, "name", "uploaded_image")
    suffix = Path(resolved_name).suffix.lower()

    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file type '{suffix}'. "
            "Please upload JPG, JPEG, PNG, or WEBP."
        )

    if isinstance(file_obj, (str, Path)):
        path = Path(file_obj)

        if not path.exists():
            raise ImageValidationError(f"Image file not found: {path}")

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported file type '{path.suffix}'. "
                "Please upload JPG, JPEG, PNG, or WEBP."
            )

        raw_bytes = path.read_bytes()
        resolved_name = path.name

    else:
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)

        raw_bytes = file_obj.read()

        if hasattr(file_obj, "seek"):
            file_obj.seek(0)

    if not raw_bytes:
        raise ImageValidationError("The uploaded file is empty.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise ImageValidationError(
            f"File size ({size_mb:.2f} MB) exceeds the maximum "
            f"allowed limit of {MAX_FILE_SIZE_MB} MB."
        )

    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            probe.verify()

    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(
            "The uploaded file is corrupted or is not a valid image."
        ) from exc

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()

            if img_format not in SUPPORTED_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{img_format or 'unknown'}'. "
                    "Only JPEG, PNG, and WEBP are allowed."
                )

            width, height = img.size

            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ImageValidationError(
                    f"Image resolution ({width}x{height}) is too small. "
                    f"Minimum required is {MIN_IMAGE_DIMENSION}x"
                    f"{MIN_IMAGE_DIMENSION} pixels."
                )

            rgb_image = img.convert("RGB")

    except ImageValidationError:
        raise

    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(
            f"Failed to decode image: {exc}"
        ) from exc

    metadata = {
        "filename": resolved_name,
        "format": img_format,
        "width": width,
        "height": height,
        "mode": "RGB",
        "size_kb": round(len(raw_bytes) / 1024, 2),
    }

    return rgb_image, metadata