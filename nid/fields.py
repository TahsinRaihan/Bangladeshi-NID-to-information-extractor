"""Single source of truth for card classes and field classes.

configs/card_pose.yaml and configs/fields.yaml MUST match these lists
(tests/test_fields_consistency.py checks it).
Final field list is confirmed from real cards in Execution Plan Step 5 (docs/card_fields.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CardClass(str, Enum):
    """Output classes of the YOLOv8-pose card model (Execution Plan Step 14)."""

    SMART_FRONT = "smart_front"
    SMART_BACK = "smart_back"
    OLD_FRONT = "old_front"
    OLD_BACK = "old_back"


CARD_CLASSES: list[CardClass] = [
    CardClass.SMART_FRONT,
    CardClass.SMART_BACK,
    CardClass.OLD_FRONT,
    CardClass.OLD_BACK,
]


class Side(str, Enum):
    FRONT = "front"
    BACK = "back"


class Reader(str, Enum):
    """Which component reads a field."""

    BANGLA = "bn"          # our trained Bangla PaddleOCR recognizer
    ENGLISH = "en"         # pretrained PaddleOCR English recognizer
    BANGLA_LINES = "bn_lines"  # text-line detection inside the box, then Bangla recognizer per line
    BARCODE = "barcode"    # zxing-cpp PDF417
    IGNORE = "ignore"      # detected only so we can skip it (portrait, signature)


@dataclass(frozen=True)
class FieldSpec:
    class_id: int
    name: str
    side: Side
    reader: Reader
    required: bool
    allowed_chars: str | None = None  # restricts decoding for English fields (Execution Plan Step 17)


_DIGITS = "0123456789"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTH_LETTERS = "".join(sorted(set("".join(_MONTHS))))  # letters used in "04 Oct 1988" style dates

FIELDS: list[FieldSpec] = [
    FieldSpec(0, "name_bn", Side.FRONT, Reader.BANGLA, required=True),
    FieldSpec(1, "name_en", Side.FRONT, Reader.ENGLISH, required=True,
              allowed_chars="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .-"),
    FieldSpec(2, "father_bn", Side.FRONT, Reader.BANGLA, required=True),
    FieldSpec(3, "mother_bn", Side.FRONT, Reader.BANGLA, required=True),
    FieldSpec(4, "spouse_bn", Side.FRONT, Reader.BANGLA, required=False),
    FieldSpec(5, "dob", Side.FRONT, Reader.ENGLISH, required=True,
              allowed_chars=_DIGITS + _MONTH_LETTERS + " "),
    FieldSpec(6, "nid_no", Side.FRONT, Reader.ENGLISH, required=True, allowed_chars=_DIGITS + " "),
    FieldSpec(7, "portrait", Side.FRONT, Reader.IGNORE, required=False),
    FieldSpec(8, "signature", Side.FRONT, Reader.IGNORE, required=False),
    FieldSpec(9, "address_bn", Side.BACK, Reader.BANGLA_LINES, required=True),
    FieldSpec(10, "blood_group", Side.BACK, Reader.ENGLISH, required=False, allowed_chars="ABO+-"),
    FieldSpec(11, "birth_place", Side.BACK, Reader.BANGLA, required=False),
    FieldSpec(12, "issue_date", Side.BACK, Reader.BANGLA, required=False),
    FieldSpec(13, "barcode", Side.BACK, Reader.BARCODE, required=False),
]

FIELDS_BY_NAME: dict[str, FieldSpec] = {f.name: f for f in FIELDS}
FIELDS_BY_ID: dict[int, FieldSpec] = {f.class_id: f for f in FIELDS}

# Fields where any doubt forces explicit user confirmation (Execution Plan Step 25)
CRITICAL_FIELDS: frozenset[str] = frozenset({"nid_no", "dob"})

# Valid NID number lengths per card type (Execution Plan Step 23)
NID_LENGTHS: dict[str, tuple[int, ...]] = {"smart": (10,), "old": (13, 17)}

BLOOD_GROUPS: frozenset[str] = frozenset({"A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"})
