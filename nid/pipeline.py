"""End-to-end extraction: front + back photo -> JSON (Execution Plan Step 26).

Order:
  19 quality.decode_image / check_resolution
  14 card_detector.detect          -> class + 4 corners, side/type checks
  20 geometry.compute_homography / warp_card -> flat 1600 x 1009 card
  19 quality.check_flat_card
  21 field_detector.detect / cut_crop
  24 enhance.enhance (only if enabled in pipeline.yaml)
  22 ocr (en / bn / address lines), barcode from the original photo
  23 postprocess (clean, validate, cross-check)
  25 confidence (scores, needs_review)
  26 ExtractionResult.to_json()

Must never crash: any error becomes a clear error code. Images stay in memory only.
"""

from __future__ import annotations

from typing import Any


class NIDExtractor:
    """Loads all models once and runs the pipeline."""

    def __init__(self, config: dict[str, Any]) -> None:
        raise NotImplementedError("Execution Plan Step 26: load all ONNX models once")

    def extract(self, front_bytes: bytes, back_bytes: bytes) -> dict[str, Any]:
        raise NotImplementedError("Execution Plan Step 26")

    @property
    def model_versions(self) -> dict[str, str]:
        raise NotImplementedError("Execution Plan Step 26")


def extract(front_bytes: bytes, back_bytes: bytes) -> dict[str, Any]:
    """Convenience wrapper using configs/pipeline.yaml."""
    raise NotImplementedError("Execution Plan Step 26")
