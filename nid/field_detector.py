"""Find field boxes on the flat card and cut crops (Execution Plan Step 21).

Runs the exported YOLOv8 detection model with onnxruntime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nid.fields import FieldSpec


@dataclass
class FieldBox:
    field: FieldSpec
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 on the flat card


class FieldDetector:
    def __init__(self, onnx_path: str, imgsz: int = 1024) -> None:
        """Load the ONNX model into an onnxruntime session."""
        raise NotImplementedError("Execution Plan Step 21")

    def detect(self, flat_card: np.ndarray) -> dict[str, FieldBox]:
        """Best box per field name. Portrait/signature are returned but later skipped."""
        raise NotImplementedError("Execution Plan Step 21")


def missing_required(boxes: dict[str, FieldBox], side: str) -> list[str]:
    """Names of required fields for this side that were not found."""
    raise NotImplementedError("Execution Plan Step 21")


def cut_crop(flat_card: np.ndarray, box: tuple[float, float, float, float], padding_px: int) -> np.ndarray:
    """Cut a padded crop from the flat card, clipped to the image."""
    raise NotImplementedError("Execution Plan Step 21")
