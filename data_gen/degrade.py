"""Damage effects that make synthetic images look like real phone photos.

Shared by generate_cards.py (Execution Plan Step 12) and generate_ocr_strips.py
(Bangla plan Step 6). Uses OpenCV + albumentations (original MIT package).

Most important first for text lines: low resolution, blur, glare/lamination haze,
JPEG, uneven light/shadow, noise, fading. Keep ~20% of samples clean.
"""

from __future__ import annotations

import numpy as np


def low_resolution(img: np.ndarray, text_height_px: tuple[int, int] = (12, 20)) -> np.ndarray:
    """Shrink so the text is 12-20 px tall, then scale back up."""
    raise NotImplementedError


def blur(img: np.ndarray) -> np.ndarray:
    """Motion blur (kernel 3-9) or defocus (radius 1-3)."""
    raise NotImplementedError


def glare(img: np.ndarray) -> np.ndarray:
    """White streaks/spots and a milky low-contrast lamination layer."""
    raise NotImplementedError


def jpeg(img: np.ndarray, quality: tuple[int, int] = (30, 90)) -> np.ndarray:
    raise NotImplementedError


def lighting(img: np.ndarray) -> np.ndarray:
    """Uneven brightness, soft shadows, low-light gamma."""
    raise NotImplementedError


def noise(img: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def fade(img: np.ndarray) -> np.ndarray:
    """Lower ink contrast and add yellow tint (old cards)."""
    raise NotImplementedError


def perspective_scene(card: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paste a flat card on a background with tilt (<=35 deg), any rotation, scale 30-90%.

    Returns (scene image, 4 corners in card order). Execution Plan Step 12.
    """
    raise NotImplementedError


def random_damage(img: np.ndarray, level: str) -> np.ndarray:
    """Apply a random mix. level: 'clean' | 'light' | 'medium' | 'heavy'."""
    raise NotImplementedError
