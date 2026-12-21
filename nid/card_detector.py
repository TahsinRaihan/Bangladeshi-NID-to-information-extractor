"""Find the card: class (type + side) and 4 corners (Execution Plan Step 14 / 20).

Runs the exported YOLOv8-pose model with onnxruntime (no Ultralytics at runtime).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nid.fields import CardClass


@dataclass
class CardDetection:
    card_class: CardClass
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in the original photo
    corners: np.ndarray                      # (4, 2) TL, TR, BR, BL in card order
    corner_scores: np.ndarray                # (4,)
    area_ratio: float                        # card box area / image area


class CardDetector:
    def __init__(self, onnx_path: str, imgsz: int = 640) -> None:
        """Load the ONNX model into an onnxruntime session."""
        raise NotImplementedError("Execution Plan Step 14/20")

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        """Letterbox to imgsz. Return the tensor, scale and padding."""
        raise NotImplementedError("Execution Plan Step 20")

    def postprocess(self, output: np.ndarray, scale: float, pad: tuple[int, int]) -> list[CardDetection]:
        """Decode YOLOv8-pose output (boxes, classes, keypoints), run NMS, map back to the photo."""
        raise NotImplementedError("Execution Plan Step 20")

    def detect(self, image: np.ndarray) -> list[CardDetection]:
        """All card detections in the photo, best first."""
        raise NotImplementedError("Execution Plan Step 20")
