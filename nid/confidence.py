"""Combine signals into a calibrated confidence and decide on review (Execution Plan Step 25).

Thresholds are set per field on REAL val so that wrong-but-not-flagged values
stay under the targets (e.g. nid_no <= 0.2%).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Signals:
    min_char_score: float
    mean_char_score: float
    validation_passed: bool
    barcode_agrees: bool | None = None      # None = no barcode value for this field
    place_match_score: float | None = None  # fuzzy match to the official list, 0-100
    had_disallowed_chars: bool = False


def field_confidence(name: str, signals: Signals) -> float:
    """Calibrated 0-1 score for one field."""
    raise NotImplementedError("Execution Plan Step 25")


def needs_review(name: str, confidence: float, signals: Signals, thresholds: dict[str, float]) -> bool:
    """True if the field must be shown for user review. Barcode mismatch always flags."""
    raise NotImplementedError("Execution Plan Step 25")


def calibrate_thresholds(val_predictions: list[dict], targets: dict[str, float]) -> dict[str, float]:
    """Pick per-field cut-offs on real val that meet the false-confidence targets."""
    raise NotImplementedError("Execution Plan Step 25")
