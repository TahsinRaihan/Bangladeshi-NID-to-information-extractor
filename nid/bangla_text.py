"""Bangla text tools used EVERYWHERE: data generation, labels, training, eval, live service.

Bangla_OCR_Training_Plan.md, Step 3. Tests: tests/test_bangla_text.py.

Standard form (decided 2026-12-22):
  - য় ড় ঢ় are ONE character each (U+09DF, U+09DC, U+09DD).
  - ৎ is U+09CE; "ত + ্ + ZWJ" is turned into it.
  - ZWJ/ZWNJ are removed, except the ZWJ in "র + ্ + ZWJ + য" (র‍্যাব), which changes the shape.

Python's unicodedata NFC splits য় ড় ঢ় into two characters, so normalize() must be the
LAST thing done to a label. Never run NFC on a label after normalize().
"""

from __future__ import annotations

import re
import unicodedata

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
ZWJ = "\u200d"
ZWNJ = "\u200c"
KHANDA_TA = "\u09ce"  # ৎ

# Two-character form -> the one-character standard form
NUKTA_LETTERS = {
    "\u09af\u09bc": "\u09df",  # য + ় -> য়
    "\u09a1\u09bc": "\u09dc",  # ড + ় -> ড়
    "\u09a2\u09bc": "\u09dd",  # ঢ + ় -> ঢ়
}

# Invisible characters that are always removed (ZWJ is handled separately)
_INVISIBLE = {ZWNJ, "\u200b", "\u2060", "\ufeff", "\u00ad"}
# Every ZWJ except the one in র + ্ + ZWJ + য, the only place it changes what is drawn
# (র‍্যাব vs র্যাব)
_ZWJ_TO_DROP = re.compile(f"(?<!\u09b0{HASANT}){ZWJ}|{ZWJ}(?!\u09af)")

_DIGIT_TABLE = str.maketrans(BANGLA_DIGITS, ASCII_DIGITS)

# A consonant cluster: consonant (+ nukta), then any number of "্ (+ ZWJ) consonant (+ nukta)"
_CONSONANT = "[\u0995-\u09b9\u09dc\u09dd\u09df\u09f0\u09f1]"
_CLUSTER = f"{_CONSONANT}{NUKTA}?(?:{HASANT}{ZWJ}?{_CONSONANT}{NUKTA}?)*"
_PRE = "[" + "".join(PRE_BASE_SIGNS) + "]"
_CLUSTER_THEN_SIGN = re.compile(f"({_CLUSTER})({_PRE})")
_SIGN_THEN_CLUSTER = re.compile(f"({_PRE})({_CLUSTER})")


def normalize(text: str) -> str:
    """Make the same text always have the same Unicode form.

    NFC; one fixed form for য় ড় ঢ় and ৎ; remove ZWJ/ZWNJ; single spaces; trim.
    """
    text = unicodedata.normalize("NFC", text)
    # ত্ + ZWJ is the old way of typing ৎ
    text = text.replace("\u09a4" + HASANT + ZWJ, KHANDA_TA)
    text = _ZWJ_TO_DROP.sub("", text)
    text = "".join(ch for ch in text if ch not in _INVISIBLE)
    for two, one in NUKTA_LETTERS.items():
        text = text.replace(two, one)
    return " ".join(text.split())


def to_visual_order(text: str) -> str:
    """Split ো/ৌ and move ি ে ৈ BEFORE the consonant cluster they belong to.

    Examples: কি -> িক, ক্ষি -> িক্ষ, কো -> েকা
    Input should be normalize()d first. Round trip is exact when every ি ে ৈ ো ৌ
    comes right after a consonant cluster (true for correctly typed Bangla).
    """
    for sign, parts in SPLIT_SIGNS.items():
        text = text.replace(sign, parts)
    return _CLUSTER_THEN_SIGN.sub(r"\2\1", text)


def from_visual_order(text: str) -> str:
    """Exact reverse of to_visual_order(). Round trip must hold for 100% of the corpus."""
    text = _SIGN_THEN_CLUSTER.sub(r"\2\1", text)
    for sign, parts in SPLIT_SIGNS.items():
        text = text.replace(parts, sign)
    return text


def bn_to_ascii_digits(text: str) -> str:
    """০১২৩৪৫৬৭৮৯ -> 0123456789. Post-processing only; labels keep digits as printed."""
    return text.translate(_DIGIT_TABLE)
