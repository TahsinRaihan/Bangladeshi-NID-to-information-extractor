"""Optional crop enhancement (Execution Plan Step 24). OFF by default.

CLAHE, upscaling and filtering can break thin Bangla strokes, so nothing here is used
unless the A/B test on real val says it helps (configs/pipeline.yaml -> enhancement).
Result goes in eval/reports/enhancement_ab.md.

Possible outcomes of the A/B test:
  - better everywhere      -> enhancement.enabled: true
  - better on bad crops    -> enhance only when needs_enhancement() is True
  - not better             -> leave it off
"""

from __future__ import annotations

import numpy as np


def clahe(crop: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Contrast-limited histogram equalization on the L channel."""
    raise NotImplementedError("Execution Plan Step 24")


def upscale(crop: np.ndarray, factor: float = 2.0) -> np.ndarray:
    """Bicubic upscale for small crops."""
    raise NotImplementedError("Execution Plan Step 24")


def denoise(crop: np.ndarray) -> np.ndarray:
    """Edge-keeping bilateral filter."""
    raise NotImplementedError("Execution Plan Step 24")


def needs_enhancement(crop: np.ndarray, cfg: dict) -> bool:
    """True if the crop fails a sharpness / contrast check."""
    raise NotImplementedError("Execution Plan Step 24")


def enhance(crop: np.ndarray, cfg: dict) -> np.ndarray:
    """Apply the steps chosen by the A/B test. Returns the crop unchanged when disabled."""
    raise NotImplementedError("Execution Plan Step 24")
