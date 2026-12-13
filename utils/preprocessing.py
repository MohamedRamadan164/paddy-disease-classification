"""Image reading, resizing and normalisation.

The same functions are used by the training pipeline and by the Streamlit app, so
training-time and inference-time preprocessing cannot drift apart.
"""
import hashlib
import logging
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class ImageReadError(Exception):
    """Raised when a file cannot be read or decoded as an image."""


def read_image_bytes(image_path: Path) -> bytes:
    """Return the raw bytes of an image file."""
    try:
        return Path(image_path).read_bytes()
    except OSError as exc:
        raise ImageReadError(f"Cannot read file {image_path}: {exc}") from exc


def decode_image(raw: bytes, source: str = "<bytes>") -> np.ndarray:
    """Decode raw bytes to an RGB uint8 array (H, W, 3).

    cv2.imdecode is used instead of cv2.imread so that Windows paths with
    non-ASCII characters work.
    """
    buffer = np.frombuffer(raw, dtype=np.uint8)
    if buffer.size == 0:
        raise ImageReadError(f"Empty file: {source}")
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageReadError(f"Corrupted or unsupported image: {source}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_rgb(image: np.ndarray, size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Resize an RGB image to (size, size). Aspect ratio is not preserved (as in the paper)."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {image.shape}")
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def load_and_resize(image_path: Path, size: int = config.IMAGE_SIZE) -> Tuple[np.ndarray, int, int, str]:
    """Read one image file.

    Returns (resized RGB uint8 array, original height, original width, md5 of file bytes).
    Raises ImageReadError for unreadable files.
    """
    raw = read_image_bytes(image_path)
    image = decode_image(raw, source=str(image_path))
    height, width = image.shape[:2]
    return resize_rgb(image, size), height, width, hashlib.md5(raw).hexdigest()


def normalize(images: np.ndarray) -> np.ndarray:
    """Scale uint8 pixels to float32 in [0, 1]."""
    return images.astype(np.float32) / config.PIXEL_SCALE
