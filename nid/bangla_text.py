"""Bangla text tools used EVERYWHERE: data generation, labels, training, eval, live service.

Bangla_OCR_Training_Plan.md, Step 3. Tests: tests/test_bangla_text.py.
"""

from __future__ import annotations

BANGLA_DIGITS = "০১২৩৪৫৬৭৮৯"
ASCII_DIGITS = "0123456789"

# Vowel signs drawn to the LEFT of their consonant but stored AFTER it in Unicode
PRE_BASE_SIGNS = ("\u09bf", "\u09c7", "\u09c8")  # ি ে ৈ
# Two-part vowel signs and their split forms
SPLIT_SIGNS = {
    "\u09cb": "\u09c7\u09be",  # ো -> ে + া
    "\u09cc": "\u09c7\u09d7",  # ৌ -> ে + ৗ
}
HASANT = "\u09cd"  # ্
NUKTA = "\u09bc"   # ়


def normalize(text: str) -> str:
    """Make the same text always have the same Unicode form.

    NFC; one fixed form for য় ড় ঢ় and ৎ; remove ZWJ/ZWNJ; single spaces; trim.
    """
    raise NotImplementedError("Bangla plan Step 3a")


def to_visual_order(text: str) -> str:
    """Split ো/ৌ and move ি ে ৈ BEFORE the consonant cluster they belong to.

    Examples: কি -> িক, ক্ষি -> িক্ষ, কো -> েকা
    """
    raise NotImplementedError("Bangla plan Step 3b")


def from_visual_order(text: str) -> str:
    """Exact reverse of to_visual_order(). Round trip must hold for 100% of the corpus."""
    raise NotImplementedError("Bangla plan Step 3b")


def bn_to_ascii_digits(text: str) -> str:
    """০১২৩৪৫৬৭৮৯ -> 0123456789. Post-processing only; labels keep digits as printed."""
    raise NotImplementedError("Bangla plan Step 3c")
