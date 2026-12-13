"""Strict OpenCV image loading with actionable error messages."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from opensight.exceptions import MissingDataError, UnreadableImageError, UnsupportedFileError


def load_image(
    image_path: str | Path,
    supported_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff"),
) -> np.ndarray:
    """Validate extension and decode an image into a 3-channel uint8 BGR array."""
    path = Path(image_path)
    if not path.is_file():
        raise MissingDataError(f"Image file does not exist: {path}")

    ext = path.suffix.lower()
    if ext not in supported_extensions:
        raise UnsupportedFileError(
            f"Unsupported image file format '{ext or '(none)'}' for '{path.name}'. "
            f"Supported extensions: {', '.join(supported_extensions)}."
        )

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise UnreadableImageError(
            f"OpenCV could not decode image '{path.name}'. The file may be corrupted or not a valid image."
        )

    if img.ndim != 3 or img.shape[2] != 3:
        raise UnreadableImageError(
            f"Expected a 3-channel color image for '{path.name}', got shape {img.shape}."
        )

    return img
