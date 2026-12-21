"""Input handling and photo quality checks (Execution Plan Step 19).

Thresholds come from configs/pipeline.yaml -> quality (calibrate on REAL val).
"""

from __future__ import annotations

import numpy as np

from nid.schemas import RejectReason


def decode_image(data: bytes, max_file_mb: float) -> np.ndarray:
    """Check size/format, decode to BGR, apply EXIF rotation, drop EXIF.

    Raises ValueError(RejectReason.BAD_FILE) on bad input.
    """
    raise NotImplementedError("Execution Plan Step 19")


def check_resolution(image: np.ndarray, min_short_side_px: int) -> RejectReason | None:
    """Return TOO_SMALL if the short side is below the minimum."""
    raise NotImplementedError("Execution Plan Step 19")


def blur_score(image: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper)."""
    raise NotImplementedError("Execution Plan Step 19")


def glare_ratio(image: np.ndarray) -> float:
    """Share of near-white (clipped) pixels inside text areas of the flat card."""
    raise NotImplementedError("Execution Plan Step 19")


def mean_brightness(image: np.ndarray) -> float:
    """Mean gray level of the flat card."""
    raise NotImplementedError("Execution Plan Step 19")


def check_flat_card(card: np.ndarray, cfg: dict) -> RejectReason | None:
    """Run blur, glare and brightness checks on the flattened card. None = OK."""
    raise NotImplementedError("Execution Plan Step 19")
