"""Output data structures and reject codes (Execution Plan Step 26)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RejectReason(str, Enum):
    """Why a photo was rejected. The app shows a message per code (Execution Plan Step 19)."""

    BAD_FILE = "BAD_FILE"            # not JPEG/PNG, too large, cannot decode
    TOO_SMALL = "TOO_SMALL"          # short side under the minimum
    NO_CARD = "NO_CARD"              # no card, or more than one card
    WRONG_SIDE = "WRONG_SIDE"        # front image is a back, or the other way round
    TYPE_MISMATCH = "TYPE_MISMATCH"  # front and back are different card types
    TOO_BLURRY = "TOO_BLURRY"
    GLARE = "GLARE"
    TOO_DARK = "TOO_DARK"


class Flag(str, Enum):
    """Reasons a record needs review."""

    MISSING_FIELD = "missing_field"
    LOW_CONFIDENCE = "low_confidence"
    VALIDATION_FAILED = "validation_failed"
    BARCODE_MISMATCH = "barcode_mismatch"
    BARCODE_UNREADABLE = "barcode_unreadable"
    DISALLOWED_CHARS = "disallowed_chars"


@dataclass
class FieldResult:
    value: str | None
    confidence: float
    source: str = "ocr"                 # "ocr", "barcode", "ocr+barcode"
    value_clean: str | None = None      # e.g. name without prefixes (মোঃ, মৃত ...)
    char_scores: list[float] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class AddressResult:
    raw: str | None
    house: str | None = None
    village_road: str | None = None
    post_office: str | None = None
    post_code: str | None = None
    upazila_thana: str | None = None
    district: str | None = None
    confidence: float = 0.0


@dataclass
class ExtractionResult:
    status: str                         # "ok" or "rejected"
    card_type: str | None = None        # "smart" or "old"
    fields: dict[str, FieldResult] = field(default_factory=dict)
    address: AddressResult | None = None
    flags: list[str] = field(default_factory=list)
    needs_review: bool = False
    reject_side: str | None = None
    reject_reason: RejectReason | None = None
    model_versions: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict:
        """Convert to the JSON shape documented in Execution Plan Step 26."""
        raise NotImplementedError("Execution Plan Step 26: JSON output shape")
