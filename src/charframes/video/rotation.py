"""Image rotation helpers honoring video display rotation metadata."""

from __future__ import annotations

import cv2
import numpy as np

from charframes.video.probe import normalize_rotation


def apply_rotation_rgb(image_rgb: np.ndarray, rotation: int) -> np.ndarray:
    """Rotate an RGB numpy array clockwise by normalized display rotation degrees."""
    angle = normalize_rotation(rotation)
    if angle == 90:
        return cv2.rotate(image_rgb, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image_rgb, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image_rgb
