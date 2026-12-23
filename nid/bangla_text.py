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

# Longest training label, in characters (both Unicode and visual order).
# The recognizer's max_text_length is 70 (configs/bn_rec.overrides.yml), but PaddleOCR's NRTR
# head adds start + end tokens and DROPS any label with length >= max_text_length - 1, silently
# (ppocr/data/imaug/label_ops.py, NRTRLabelEncode). So labels must be at most 70 - 2 = 68.
MAX_LABEL_LEN = 68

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
_INVISIBLE = {ZWNJ, "\u200b", "\u2060", "\ufeff", "\u00ad",
              # text-direction marks (copied text often has them; they draw nothing)
              "\u200e", "\u200f", "\u061c", *map(chr, range(0x202a, 0x202f)), *map(chr, range(0x2066, 0x206a))}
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

    NFC; one fixed form for য় ড় ঢ় and ৎ; remove ZWJ/ZWNJ and other invisible marks;
    single spaces; trim.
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


# ---------------------------------------------------------------- label character set

# Every character a label may contain (Unicode order). Anything else is not on NID cards
# (Assamese ৰ ৱ, ঌ, a lone ়, quotes, %, ;) and must not get into training labels.
BANGLA_VOWELS = "\u0985\u0986\u0987\u0988\u0989\u098a\u098b\u098f\u0990\u0993\u0994"  # অ আ ই ঈ উ ঊ ঋ এ ঐ ও ঔ
BANGLA_CONSONANTS = "".join(chr(c) for c in range(0x0995, 0x09ba)
                            if c not in (0x09a9, 0x09b1, 0x09b3, 0x09b4, 0x09b5)) + "\u09dc\u09dd\u09df\u09ce"
BANGLA_SIGNS = ("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc"  # া ি ী ু ূ ৃ ে ৈ ো ৌ
                + HASANT + "\u0982\u0983\u0981")                                 # ্ ং ঃ ঁ
BANGLA_LABEL_CHARS = BANGLA_VOWELS + BANGLA_CONSONANTS + BANGLA_SIGNS + BANGLA_DIGITS
OTHER_LABEL_CHARS = ASCII_DIGITS + ":-/,.()'"
LABEL_CHARS = frozenset(BANGLA_LABEL_CHARS + OTHER_LABEL_CHARS + " " + ZWJ)  # ZWJ only in র‍্য


def has_only_label_chars(text: str) -> bool:
    return set(text) <= LABEL_CHARS


# A conjunct: consonant (+ ়), then one or more "্ (+ ZWJ) consonant (+ ়)"
_CONJUNCT = re.compile(f"{_CONSONANT}{NUKTA}?(?:{HASANT}{ZWJ}?{_CONSONANT}{NUKTA}?)+")


def conjuncts(text: str) -> list[str]:
    """All conjuncts in the text, in order. Example: লক্ষ্মী স্টেশন -> [ক্ষ্ম, স্ট]"""
    return _CONJUNCT.findall(text)


# A vowel sign (or ্ ং ঃ ঁ) at the start of a word has no letter to belong to: a typo
# (Wikipedia has some, e.g. "িনোভেশন") or a visual-order label in the wrong place.
_SIGN_STARTS_WORD = re.compile("(?:^|(?<=[ /,:(-]))[\u0981-\u0983\u09be-\u09cd\u09d7]")


def sign_starts_word(text: str) -> bool:
    """True if some word starts with a vowel sign (never true for correct Unicode-order text)."""
    return bool(_SIGN_STARTS_WORD.search(text))
