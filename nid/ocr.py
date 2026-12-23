"""Text recognition (Execution Plan Step 22).

- English fields: pretrained PaddleOCR English recognizer (ONNX), with allowed-character limits.
- Bangla fields: our trained Bangla recognizer (ONNX) + ben_dict.txt.
- Address: PP-OCRv5 text detection inside the address crop -> lines -> Bangla recognizer per line.

Inference rules (Bangla_OCR_Training_Plan.md Step 17):
  same dictionary, use_space_char=True, height 48, width by aspect ratio (max 640),
  then from_visual_order() (if used) -> normalize().
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RecResult:
    text: str
    char_scores: list[float] = field(default_factory=list)

    @property
    def min_score(self) -> float:
        return min(self.char_scores) if self.char_scores else 0.0

    @property
    def mean_score(self) -> float:
        return sum(self.char_scores) / len(self.char_scores) if self.char_scores else 0.0


class TextRecognizer:
    """CTC text-line recognizer running a PaddleOCR model exported to ONNX."""

    def __init__(self, onnx_path: str, dict_path: str, use_space_char: bool = True,
                 image_height: int = 48, max_width: int = 640) -> None:
        raise NotImplementedError("Execution Plan Step 22")

    def preprocess(self, crop: np.ndarray) -> np.ndarray:
        """Resize to height 48 keeping aspect ratio (max width 640), normalize, pad."""
        raise NotImplementedError("Execution Plan Step 22")

    def decode(self, logits: np.ndarray) -> RecResult:
        """Greedy CTC decode with per-character scores."""
        raise NotImplementedError("Execution Plan Step 22")

    def recognize(self, crops: list[np.ndarray]) -> list[RecResult]:
        raise NotImplementedError("Execution Plan Step 22")


class BanglaRecognizer(TextRecognizer):
    """Adds from_visual_order() (if enabled) and normalize() after decoding."""

    def __init__(self, *args, visual_order_labels: bool, **kwargs) -> None:
        # Required, no default: it must match how the shipped model was trained (pipeline.yaml
        # bangla.visual_order_labels, set from the Stage 1 pilot). Reject anything but a real bool.
        raise NotImplementedError("Execution Plan Step 22 / Bangla plan Step 17")


class TextLineDetector:
    """PP-OCRv5 mobile text detection (ONNX), used only inside the address box."""

    def __init__(self, onnx_path: str) -> None:
        raise NotImplementedError("Execution Plan Step 22")

    def split_lines(self, crop: np.ndarray) -> list[np.ndarray]:
        """Line crops sorted top to bottom."""
        raise NotImplementedError("Execution Plan Step 22")


def apply_allowed_chars(result: RecResult, allowed: str) -> tuple[RecResult, bool]:
    """Remove characters outside `allowed`. Return (result, had_disallowed)."""
    raise NotImplementedError("Execution Plan Step 17")
