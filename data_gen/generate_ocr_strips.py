"""Generate synthetic Bangla text-line images + PaddleOCR labels (Bangla plan Step 6).

Text mix: names 30%, address lines 30%, short fields 10%, coverage text 15%, hard cases 15%.
Fonts: 70% main fonts, 30% others. Text height 24-64 px. Made-up card-like backgrounds
(real template patches can be added with --backgrounds, on an office machine only).
Crop jitter: padding 0-10 px, 10% cut 1-3 px into text, rotation +-3 deg, slight shear.
Damage: data_gen/degrade.py LEVEL_MIX (10% clean, the rest light / medium / heavy).

Labels: raw -> normalize() -> to_visual_order() (visual file only) -> write.
Two label files are written for the same images, so the Stage 1 pilot can compare both:
  synth_<split>.txt          Unicode order
  synth_<split>_visual.txt   visual order
Max label length 70 characters in BOTH forms (long lines are cut at a comma or space).
Label line: "synth/images/<split>_<id>.jpg<TAB>label", path relative to data/ocr
(data_dir in configs/bn_rec.yml). UTF-8 no BOM, LF.

Counts: pilot 50,000; full 400,000; synthetic val 5,000 (different seed).

Usage (inside env-paddle):
    python -m data_gen.generate_ocr_strips --split pilot --count 50000
    python -m data_gen.generate_ocr_strips --split val --count 5000
"""

from __future__ import annotations

from data_gen.text_render import REPO_ROOT, enable_bangla_shaping

enable_bangla_shaping()  # must run before PIL.ImageFont is imported

import argparse  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import date  # noqa: E402
from itertools import accumulate  # noqa: E402
from pathlib import Path  # noqa: E402

from data_gen.corpora.build_corpora import fake_dob, fake_issue_date, to_bn_digits  # noqa: E402
from nid.bangla_text import HASANT, NUKTA, ZWJ, bn_to_ascii_digits, normalize, to_visual_order  # noqa: E402

MAX_LABEL_LEN = 70
CORPORA_DIR = REPO_ROOT / "data" / "corpora"

TEXT_MIX = {"name": 0.30, "address": 0.30, "short": 0.10, "coverage": 0.15, "hard": 0.15}

# Fixed "today" for fake dates, so the same seed always makes the same data.
REFERENCE_DAY = date(2026, 12, 1)

# Printed field labels. Real crops may or may not include them, so some lines get one.
NAME_FIELD_LABELS = ["নাম: ", "পিতা: ", "মাতা: ", "স্বামী: ", "স্ত্রী: "]
FIELD_LABEL_SHARE = 0.15

_CONS = "[\u0995-\u09b9\u09dc\u09dd\u09df\u09f0\u09f1]"
_CONJUNCT = re.compile(f"{_CONS}{NUKTA}?(?:{HASANT}{ZWJ}?{_CONS}{NUKTA}?)+")
_BANGLA_WORD = re.compile("[\u0980-\u09ff\u200d]+")

# Hard features for the "hard cases" lines: (pattern, score per match).
HARD_FEATURES = [
    (re.compile("[\u09bf\u09c7\u09c8]"), 1.0),                # ি ে ৈ (drawn before the letter)
    (re.compile("[\u09cb\u09cc]"), 1.5),                      # ো ৌ (two-part signs)
    (re.compile(f"\u09b0{HASANT}(?={_CONS})"), 1.5),          # reph র্
    (re.compile(f"{HASANT}\u09af"), 1.5),                     # ya-phala ্য
    (re.compile(f"{HASANT}\u09b0"), 1.5),                     # ra-phala ্র
    (re.compile("ক্ষ্ম|ক্ষ|জ্ঞ|ন্ত|স্ট"), 2.0),               # named conjuncts
    (re.compile("[\u09ac\u09b0\u09a1\u09dc\u09a2\u09dd\u09af\u09df\u0982\u0983]"), 0.5),  # ব/র ড/ড় ঢ/ঢ় য/য় ং/ঃ
]
HARD_MIN_SCORE = 3.0


# ---------------------------------------------------------------- labels

def label_forms(text: str) -> tuple[str, str]:
    """(Unicode-order label, visual-order label) for already normalized text."""
    return text, to_visual_order(text)


def fit_label(text: str, max_len: int = MAX_LABEL_LEN) -> str:
    """Normalize, then cut at a comma (or else a space) until both label forms fit max_len.

    The visual form is never shorter (ো and ৌ become two characters), so that one is checked.
    """
    text = normalize(text)
    while len(to_visual_order(text)) > max_len:
        spaces = [i for i, ch in enumerate(text) if ch == " "]
        fits = [i for i in spaces if len(to_visual_order(text[:i])) <= max_len]
        after_comma = [i for i in fits if text[i - 1] == ","]
        if after_comma:
            text = text[:after_comma[-1]]
        elif fits:
            text = text[:fits[-1]]
        else:  # one very long word: hard cut, never ending in a hasant
            text = text[:max_len].rstrip(HASANT + ZWJ)
        text = normalize(text)
    return text


def wrap_text(text: str, max_chars: int) -> list[str]:
    """Break text into lines of at most max_chars at spaces, like a card's address box."""
    lines, line = [], ""
    for word in text.split(" "):
        if line and len(line) + 1 + len(word) > max_chars:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    if line:
        lines.append(line)
    return lines


# ---------------------------------------------------------------- text

def _read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [s for s in (normalize(line) for line in f) if s]


def conjuncts(text: str) -> list[str]:
    return _CONJUNCT.findall(text)


def coverage_units(text: str) -> set[str]:
    """Conjuncts and single Bangla characters in the text."""
    return set(conjuncts(text)) | {ch for ch in text if "\u0980" <= ch <= "\u09ff"}


def coverage_weights(lines: list[str]) -> list[float]:
    """Weight lines by how rare their conjuncts and characters are, so rare ones are drawn more."""
    counts = Counter(u for line in lines for u in coverage_units(line))
    return [0.05 + sum(1 / math.sqrt(counts[u]) for u in coverage_units(line)) for line in lines]


def hard_score(word: str) -> float:
    return sum(len(p.findall(word)) * w for p, w in HARD_FEATURES)


class TextMaker:
    """Makes the raw (unnormalized-safe) text for each line, from the Step 3 word lists."""

    def __init__(self, corpora_dir: Path = CORPORA_DIR):
        self.names = _read_lines(corpora_dir / "names_bn.txt")
        self.addresses = _read_lines(corpora_dir / "addresses_bn.txt")
        self.places = _read_lines(corpora_dir / "places_bn.txt")
        self.general = _read_lines(corpora_dir / "general_bn.txt")
        streets = corpora_dir / "streets_bn.txt"
        self.streets = _read_lines(streets) if streets.exists() else []

        self._general_cum = list(accumulate(coverage_weights(self.general)))

        words = {w for line in self.names + self.places + self.streets + self.general
                 for w in _BANGLA_WORD.findall(line)}
        scored = sorted((w, s) for w in words if (s := hard_score(w)) >= HARD_MIN_SCORE)
        self.hard_words = [w for w, _ in scored]
        self._hard_cum = list(accumulate(s for _, s in scored))

    def make(self, kind: str, rng: random.Random) -> str:
        return {"name": self.name, "address": self.address, "short": self.short,
                "coverage": self.coverage, "hard": self.hard}[kind](rng)

    def pick_kind(self, rng: random.Random) -> str:
        return rng.choices(list(TEXT_MIX), weights=list(TEXT_MIX.values()))[0]

    def name(self, rng: random.Random) -> str:
        text = rng.choice(self.names)
        if rng.random() < FIELD_LABEL_SHARE:
            text = rng.choice(NAME_FIELD_LABELS) + text
        return text

    def address(self, rng: random.Random) -> str:
        """One line of a full address, wrapped at a random box width."""
        text = rng.choice(self.addresses)
        if rng.random() < 0.10:  # some cards and forms use English digits
            text = bn_to_ascii_digits(text)
        if rng.random() < FIELD_LABEL_SHARE:
            text = "ঠিকানা: " + text
        return rng.choice(wrap_text(text, rng.randint(28, 62)))

    def short(self, rng: random.Random) -> str:
        if rng.random() < 0.5:
            text = rng.choice(self.places)
            return ("জন্মস্থান: " + text) if rng.random() < 0.25 else text
        dob = fake_dob(rng, today=REFERENCE_DAY)
        day = dob if rng.random() < 0.3 else fake_issue_date(
            dob, rng.choice(["old", "smart"]), rng, today=REFERENCE_DAY)
        sep = "-" if rng.random() < 0.1 else "/"
        text = to_bn_digits(f"{day.day:02d}{sep}{day.month:02d}{sep}{day.year}")
        return ("প্রদানের তারিখ: " + text) if rng.random() < 0.25 else text

    def coverage(self, rng: random.Random) -> str:
        """A general line chosen for rare conjuncts; half the time only a few words of it."""
        line = rng.choices(self.general, cum_weights=self._general_cum)[0]
        words = line.split(" ")
        if rng.random() < 0.5 and len(words) > 3:
            n = rng.randint(2, min(8, len(words)))
            start = rng.randint(0, len(words) - n)
            line = " ".join(words[start:start + n])
        return line

    def hard(self, rng: random.Random) -> str:
        words = rng.choices(self.hard_words, cum_weights=self._hard_cum, k=rng.randint(2, 6))
        sep = rng.choice([" ", " ", " ", ", "])
        return sep.join(words)


def main() -> None:
    raise NotImplementedError("Bangla plan Step 6")


if __name__ == "__main__":
    main()
