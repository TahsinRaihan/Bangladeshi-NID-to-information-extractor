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
Max label length 68 characters in BOTH forms (long lines are cut at a comma or space);
see MAX_LABEL_LEN in nid/bangla_text.py for why it is 68 and not 70.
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
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import date  # noqa: E402
from functools import lru_cache  # noqa: E402
from itertools import accumulate  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from data_gen import degrade  # noqa: E402
from data_gen.corpora.build_corpora import fake_dob, fake_issue_date, to_bn_digits  # noqa: E402
from nid.bangla_text import (  # noqa: E402
    HASANT, MAX_LABEL_LEN, ZWJ, bn_to_ascii_digits, conjuncts, has_only_label_chars, normalize,
    sign_starts_word, to_visual_order,
)
CORPORA_DIR = REPO_ROOT / "data" / "corpora"

TEXT_MIX = {"name": 0.30, "address": 0.30, "short": 0.10, "coverage": 0.15, "hard": 0.15}

# Fixed "today" for fake dates, so the same seed always makes the same data.
REFERENCE_DAY = date(2026, 12, 1)

# Printed field labels. Real crops may or may not include them, so some lines get one.
NAME_FIELD_LABELS = ["নাম: ", "পিতা: ", "মাতা: ", "স্বামী: ", "স্ত্রী: "]
FIELD_LABEL_SHARE = 0.15

_CONS = "[\u0995-\u09b9\u09dc\u09dd\u09df]"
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

# Targeted coverage lines: share of coverage lines, how strongly rare units are preferred
# (weight = lines_with_unit ** -TARGET_POWER), and how many corpus lines a unit needs to be a target.
TARGETED_SHARE = 0.7
TARGET_POWER = 0.5

# Letters that are rare in real Bangla text but must still reach the coverage minimum.
# In RARE_WORD_SHARE of hard-case lines, one word is picked for one of these (evenly).
RARE_LETTERS = "\u09dd\u09a2\u0994\u098a\u0990\u098b\u0988"  # ঢ় ঢ ঔ ঊ ঐ ঋ ঈ
RARE_WORD_SHARE = 0.3
TARGET_MIN_LINES = 20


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
    """Normalized lines; lines with characters that can't be on a card, or with a word that
    starts with a vowel sign (a typo), are skipped."""
    with open(path, encoding="utf-8") as f:
        return [s for s in (normalize(line) for line in f)
                if s and has_only_label_chars(s) and not sign_starts_word(s)]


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
        self._build_targets()

        words = {w for line in self.names + self.places + self.streets + self.general
                 for w in _BANGLA_WORD.findall(line)}
        scored = sorted((w, s) for w in words if (s := hard_score(w)) >= HARD_MIN_SCORE)
        self.hard_words = [w for w, _ in scored]
        self._hard_cum = list(accumulate(s for _, s in scored))
        self.rare_words = {ch: sorted(w for w in words if ch in w) for ch in RARE_LETTERS}
        self.rare_words = {ch: ws for ch, ws in self.rare_words.items() if ws}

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

    def _build_targets(self) -> None:
        """Index every corpus line by its coverage units; rarer units get a higher target weight."""
        self._lines = self.general + self.names + self.places + self.streets + self.addresses
        index: dict[str, list[int]] = {}
        for i, line in enumerate(self._lines):
            for u in coverage_units(line):
                index.setdefault(u, []).append(i)
        counts = Counter({u: len(ids) for u, ids in index.items()})
        self.targets = sorted(u for u, n in counts.items() if n >= TARGET_MIN_LINES)
        self._target_lines = [index[u] for u in self.targets]
        self._target_cum = list(accumulate(counts[u] ** -TARGET_POWER for u in self.targets))

    def coverage(self, rng: random.Random) -> str:
        """Text chosen for rare characters and conjuncts.

        Half the time: a target unit is picked first (rarer = more often), then a corpus line
        that has it, cut to a few words around it. Otherwise: a general line weighted by rarity.
        """
        if self.targets and rng.random() < TARGETED_SHARE:
            k = rng.choices(range(len(self.targets)), cum_weights=self._target_cum)[0]
            target = self.targets[k]
            line = self._lines[rng.choice(self._target_lines[k])]
            words = line.split(" ")
            hits = [i for i, w in enumerate(words) if target in w]
            if hits and len(words) > 3 and rng.random() < 0.7:
                at = rng.choice(hits)
                n = rng.randint(1, min(6, len(words)))
                start = max(0, min(at - rng.randint(0, n - 1), len(words) - n))
                line = " ".join(words[start:start + n])
            return line
        line = rng.choices(self.general, cum_weights=self._general_cum)[0]
        words = line.split(" ")
        if rng.random() < 0.5 and len(words) > 3:
            n = rng.randint(2, min(8, len(words)))
            start = rng.randint(0, len(words) - n)
            line = " ".join(words[start:start + n])
        return line

    def hard(self, rng: random.Random) -> str:
        words = rng.choices(self.hard_words, cum_weights=self._hard_cum, k=rng.randint(2, 6))
        if self.rare_words and rng.random() < RARE_WORD_SHARE:
            letter = rng.choice(sorted(self.rare_words))
            words[rng.randrange(len(words))] = rng.choice(self.rare_words[letter])
        sep = rng.choice([" ", " ", " ", ", "])
        return sep.join(words)


# ---------------------------------------------------------------- fonts

FONTS_DIR = REPO_ROOT / "data_gen" / "fonts"
# Pilot guess for the main fonts, until fonts are compared with real cards at the office.
# Names not found in the fonts folder are ignored.
MAIN_FONTS = ("Kalpurush", "NotoSerifBengali-Variable", "NotoSansBengali-Variable", "SutonnyMJ", "Nikosh")
MAIN_FONT_SHARE = 0.70
BIJOY_FONT_HINTS = ("mj",)  # SutonnyMJ etc.: Bijoy encoding, text is converted before drawing


@dataclass(frozen=True)
class FontChoice:
    path: Path
    main: bool
    bijoy: bool
    variable: bool

    @property
    def name(self) -> str:
        return self.path.stem


@lru_cache(maxsize=None)
def _font(path: str, size: int, bijoy: bool) -> ImageFont.FreeTypeFont:
    layout = ImageFont.Layout.BASIC if bijoy else ImageFont.Layout.RAQM
    return ImageFont.truetype(path, size, layout_engine=layout)


def _glyph_bitmap(path: str, ch: str) -> bytes:
    img = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(img).text((0, 0), ch, font=_font(path, 32, False), fill=255)
    return img.tobytes()


@lru_cache(maxsize=None)
def has_glyph(path: str, ch: str) -> bool:
    """False if the font would draw its 'missing glyph' box for this character."""
    return _glyph_bitmap(path, ch) != _glyph_bitmap(path, "\ue000")


def is_variable(path: Path) -> bool:
    try:
        return bool(_font(str(path), 32, False).get_variation_axes())
    except OSError:  # not a variable font
        return False


def find_fonts(fonts_dir: Path = FONTS_DIR, main_names: tuple[str, ...] = MAIN_FONTS) -> list[FontChoice]:
    """Every font in fonts_dir that can draw Bangla (directly or through Bijoy conversion)."""
    fonts = []
    for p in sorted(fonts_dir.glob("*")):
        if p.suffix.lower() not in (".ttf", ".otf"):
            continue
        bijoy = p.stem.lower().endswith(BIJOY_FONT_HINTS)
        if not bijoy and not has_glyph(str(p), "\u0995"):  # ক: skip English-only fonts
            continue
        fonts.append(FontChoice(p, p.stem in main_names, bijoy, not bijoy and is_variable(p)))
    return fonts


def can_draw(font: FontChoice, text: str) -> bool:
    if font.bijoy:
        from data_gen.unicode_to_bijoy import can_draw_in_bijoy  # needs bijoy-unicode (env-paddle)
        return can_draw_in_bijoy(text)
    return all(has_glyph(str(font.path), ch) for ch in set(text) - {" "})


def pick_font(fonts: list[FontChoice], text: str, rng: random.Random) -> FontChoice:
    """70% a main font, 30% another one; never a font that can't draw the text."""
    main = [f for f in fonts if f.main]
    other = [f for f in fonts if not f.main]
    groups = [main, other] if rng.random() < MAIN_FONT_SHARE else [other, main]
    for group in groups:
        for font in rng.sample(group, len(group)):
            if can_draw(font, text):
                return font
    raise ValueError(f"no font can draw: {text!r}")


# ---------------------------------------------------------------- drawing

TEXT_HEIGHT = (24, 64)
PAD = (0, 10)
CUT_SHARE = 0.10
CUT_PX = (1, 3)
ROTATE_DEG = 3.0
SHEAR = 0.08

# Card-like paper colors (RGB): cream, white, pale green / blue (smart card), pink, yellowed.
PAPER_COLORS = [(243, 238, 220), (246, 245, 240), (226, 238, 231), (232, 236, 244),
                (241, 229, 229), (240, 229, 192)]


def text_mask(text: str, font: FontChoice, size: int, rng: random.Random) -> np.ndarray:
    """Draw the text white on black (antialiased), cropped to the ink. Random weight and spacing."""
    pil_font = _font(str(font.path), size, font.bijoy)
    stroke = 0
    if font.variable:
        axes = pil_font.get_variation_axes()
        values = [rng.uniform(max(a["minimum"], 330), min(a["maximum"], 700)) if a["name"] == b"Weight"
                  else (a["default"] if rng.random() < 0.8 else rng.uniform(max(a["minimum"], 85), a["maximum"]))
                  for a in axes]
        pil_font.set_variation_by_axes(values)
    elif size >= 36 and rng.random() < 0.15:
        stroke = 1  # bolder print

    shown = text
    if font.bijoy:
        from data_gen.unicode_to_bijoy import unicode_to_bijoy
        shown = unicode_to_bijoy(text)

    words = shown.split(" ")
    space = pil_font.getlength(" ") * (rng.uniform(0.7, 1.6) if rng.random() < 0.4 else 1.0)
    width = int(sum(pil_font.getlength(w) for w in words) + space * len(words) + 4 * size)
    img = Image.new("L", (width, 3 * size), 0)
    draw = ImageDraw.Draw(img)
    x = float(size)
    for word in words:
        draw.text((x, size), word, font=pil_font, fill=255, stroke_width=stroke, stroke_fill=255)
        x += pil_font.getlength(word) + space
    box = img.getbbox()
    if box is None:
        raise ValueError(f"nothing drawn for {text!r} in {font.name}")
    mask = np.asarray(img.crop(box))

    if rng.random() < 0.4:  # condensed or wide print
        h, w = mask.shape
        mask = cv2.resize(mask, (max(1, round(w * rng.uniform(0.88, 1.12))), h), interpolation=cv2.INTER_AREA)
    return mask


def tilt(mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Rotate up to +-3 degrees and sometimes shear, on a canvas big enough to keep all ink."""
    h, w = mask.shape
    pad_x = PAD[1] + 4
    pad_y = PAD[1] + 4 + math.ceil(w * math.sin(math.radians(ROTATE_DEG)) / 2) + math.ceil(h * SHEAR)
    big = cv2.copyMakeBorder(mask, pad_y, pad_y, pad_x + math.ceil(h * SHEAR), pad_x + math.ceil(h * SHEAR),
                             cv2.BORDER_CONSTANT, value=0)
    bh, bw = big.shape
    turn = np.vstack([cv2.getRotationMatrix2D((bw / 2, bh / 2), rng.uniform(-ROTATE_DEG, ROTATE_DEG), 1.0),
                      [0, 0, 1]])
    shear = rng.uniform(-SHEAR, SHEAR) if rng.random() < 0.3 else 0.0
    slant = np.array([[1, shear, -shear * bh / 2], [0, 1, 0], [0, 0, 1]])
    return cv2.warpAffine(big, (turn @ slant)[:2], (bw, bh), flags=cv2.INTER_LINEAR, borderValue=0)


def crop_like_yolo(mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Crop around the ink with 0-10 px padding per side; 10% of the time cut 1-3 px into the text."""
    ys, xs = np.nonzero(mask > 40)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pads = [rng.randint(*PAD) for _ in range(4)]  # top, bottom, left, right
    if rng.random() < CUT_SHARE:
        pads[rng.randrange(4)] = -rng.randint(*CUT_PX)
    top, bottom = max(0, y0 - pads[0]), min(mask.shape[0], y1 + pads[1])
    left, right = max(0, x0 - pads[2]), min(mask.shape[1], x1 + pads[3])
    return mask[top:bottom, left:right]


def make_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Made-up card paper: a pale color, a slight gradient, often fine security-pattern lines."""
    base = np.array(PAPER_COLORS[rng.integers(len(PAPER_COLORS))], np.float32) + rng.uniform(-8, 8, 3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = 1 + rng.uniform(-0.05, 0.05) * xx / max(w, 1) + rng.uniform(-0.05, 0.05) * yy / max(h, 1)
    f = base * shade[..., None]
    if rng.random() < 0.65:
        for _ in range(int(rng.integers(1, 4))):
            a = rng.uniform(0, math.pi)
            u = xx * math.cos(a) + yy * math.sin(a)
            v = -xx * math.sin(a) + yy * math.cos(a)
            wave = rng.uniform(0, 12) * np.sin(2 * math.pi * v / rng.uniform(20, 120) + rng.uniform(0, 6.3))
            theta = 2 * math.pi * (u + wave) / rng.uniform(6, 30)
            lines = np.clip(1 - np.abs(np.sin(theta)) / rng.uniform(0.15, 0.4), 0, 1)
            f += lines[..., None] * rng.uniform(-45, -10, 3) * rng.uniform(0.25, 0.7)
    f += rng.normal(0, rng.uniform(0.5, 3), (h, w, 1))
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


@lru_cache(maxsize=64)
def _load_background(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def background_patch(paths: tuple[Path, ...], h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """A random h x w patch from one of the given template images (scaled up if too small)."""
    img = _load_background(str(paths[rng.integers(len(paths))]))
    scale = max(h / img.shape[0], w / img.shape[1], 1.0)
    if scale > 1:
        img = cv2.resize(img, (math.ceil(img.shape[1] * scale), math.ceil(img.shape[0] * scale)))
    y = int(rng.integers(0, img.shape[0] - h + 1))
    x = int(rng.integers(0, img.shape[1] - w + 1))
    return img[y:y + h, x:x + w].copy()


def ink_color(rng: np.random.Generator) -> np.ndarray:
    """Near-black, sometimes slightly blue or brown."""
    return np.clip(rng.uniform(15, 70) + rng.uniform(-12, 12, 3), 0, 255).astype(np.float32)


LIGHTER = {"heavy": "medium", "medium": "light", "light": "clean"}
MIN_CONTRAST = 25      # gray levels between paper and ink
MIN_READABLE_SHARE = 0.9


def readable(img: np.ndarray, mask: np.ndarray, size: int) -> bool:
    """True if the ink still stands out from the paper along (nearly) the whole line.

    The line is split into pieces about one text-height wide. In each piece that has ink,
    paper (median of non-ink pixels) minus ink (median of ink pixels) must be >= MIN_CONTRAST,
    in at least 90% of the pieces. A local glare spot or deep shadow over a word fails it.
    Light text on a dark background counts too (absolute difference).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ink, paper = mask > 160, mask < 10
    pieces = good = 0
    for x in range(0, mask.shape[1], max(8, size)):
        i, p = ink[:, x:x + size], paper[:, x:x + size]
        if i.sum() < 5 or p.sum() < 5:
            continue
        g = gray[:, x:x + size]
        pieces += 1
        good += abs(float(np.median(g[p])) - float(np.median(g[i]))) >= MIN_CONTRAST
    return pieces == 0 or good >= MIN_READABLE_SHARE * pieces


@dataclass
class Sample:
    image: np.ndarray
    text: str      # normalized, Unicode order
    kind: str
    font: str
    size: int
    level: str
    effects: list[str]


class StripMaker:
    """Makes one finished line image + its text. Same (seed, index) -> same sample."""

    def __init__(self, texts: TextMaker, fonts: list[FontChoice], backgrounds: tuple[Path, ...] = (),
                 level_mix: dict[str, float] | None = None):
        if not fonts:
            raise ValueError("no Bangla fonts found; run: python scripts/download_fonts.py")
        self.texts = texts
        self.fonts = fonts
        self.backgrounds = backgrounds
        self.level_mix = level_mix

    def make(self, seed: int, index: int) -> Sample:
        nrng = np.random.default_rng([seed, index])
        rng = random.Random(int(nrng.integers(2 ** 62)))

        kind = self.texts.pick_kind(rng)
        text = ""
        while not text:
            text = fit_label(self.texts.make(kind, rng))
        font = pick_font(self.fonts, text, rng)
        size = rng.randint(*TEXT_HEIGHT)

        mask = crop_like_yolo(tilt(text_mask(text, font, size, rng), rng), rng)
        h, w = mask.shape
        if self.backgrounds and nrng.random() < 0.5:
            bg = background_patch(self.backgrounds, h, w, nrng)
        else:
            bg = make_background(h, w, nrng)
        alpha = (mask.astype(np.float32) / 255 * nrng.uniform(0.8, 1.0))[..., None]
        img = np.clip(np.rint(bg * (1 - alpha) + ink_color(nrng) * alpha), 0, 255).astype(np.uint8)

        level = degrade.pick_level(nrng, self.level_mix)
        while True:
            effects = degrade.damage_plan(level, nrng)
            damaged = degrade.apply_effects(img, effects, level, text_px=size, rng=nrng)
            if level == "clean" or readable(damaged, mask, size):
                break
            level = LIGHTER[level]  # too damaged to read: try again, one level lighter
        return Sample(damaged, text, kind, font.name, size, level, effects)


# ---------------------------------------------------------------- writing

OUT_DIR = REPO_ROOT / "data" / "ocr" / "synth"
DATA_DIR = REPO_ROOT / "data" / "ocr"  # label paths are relative to this (data_dir in the config)
DEFAULT_SEEDS = {"pilot": 0, "train": 1, "val": 1000, "hard": 2000, "smoke": 3000}
JPEG_QUALITY = 95  # the damage step already adds the phone's JPEG; this one should add little
META_HEADER = "path\tkind\tfont\tsize\tlevel\teffects\n"


def write_label_line(f, rel_path: str, label: str) -> None:
    """f must be opened with encoding='utf-8', newline='\\n'."""
    if "\t" in label or "\n" in label or "\r" in label:
        raise ValueError(f"label contains TAB/newline: {rel_path}")
    f.write(f"{rel_path}\t{label}\n")


_worker: dict = {}


def _init_worker(corpora: Path, fonts_dir: Path, main_fonts: tuple[str, ...],
                 backgrounds: tuple[Path, ...], images_dir: Path) -> None:
    _worker["maker"] = StripMaker(TextMaker(corpora), find_fonts(fonts_dir, main_fonts), backgrounds)
    _worker["images_dir"] = images_dir


def _make_one(job: tuple[int, int, str]) -> tuple[str, str, str]:
    """Make and save one image. Returns (file name, text, meta columns)."""
    seed, index, split = job
    s = _worker["maker"].make(seed, index)
    name = f"{split}_{index:06d}.jpg"
    Image.fromarray(s.image).save(_worker["images_dir"] / name, quality=JPEG_QUALITY)
    meta = f"{s.kind}\t{s.font}\t{s.size}\t{s.level}\t{'+'.join(s.effects) or '-'}"
    return name, s.text, meta


def generate(split: str, count: int, seed: int, out_dir: Path = OUT_DIR, data_dir: Path = DATA_DIR,
             corpora: Path = CORPORA_DIR, fonts_dir: Path = FONTS_DIR,
             main_fonts: tuple[str, ...] = MAIN_FONTS, backgrounds: tuple[Path, ...] = (),
             workers: int = 1, overwrite: bool = False) -> list[Path]:
    """Make `count` lines; write images and the label + meta files. Returns the label files."""
    images_dir = out_dir / "images"
    labels = out_dir / f"synth_{split}.txt"
    visual = out_dir / f"synth_{split}_visual.txt"
    meta = out_dir / f"synth_{split}.meta.tsv"
    if labels.exists() and not overwrite:
        raise SystemExit(f"{labels} exists; pass --overwrite to replace it")
    images_dir.mkdir(parents=True, exist_ok=True)
    prefix = images_dir.resolve().relative_to(data_dir.resolve()).as_posix()

    init = (corpora, fonts_dir, main_fonts, backgrounds, images_dir)
    jobs = [(seed, i, split) for i in range(count)]
    if workers > 1:
        from multiprocessing import Pool
        pool = Pool(workers, initializer=_init_worker, initargs=init)
        results = pool.imap(_make_one, jobs, chunksize=32)
    else:
        pool = None
        _init_worker(*init)
        results = map(_make_one, jobs)

    try:
        with open(labels, "w", encoding="utf-8", newline="\n") as f_u, \
             open(visual, "w", encoding="utf-8", newline="\n") as f_v, \
             open(meta, "w", encoding="utf-8", newline="\n") as f_m:
            f_m.write(META_HEADER)
            for n, (name, text, columns) in enumerate(results, 1):
                rel = f"{prefix}/{name}"
                uni, vis = label_forms(text)
                write_label_line(f_u, rel, uni)
                write_label_line(f_v, rel, vis)
                f_m.write(f"{rel}\t{columns}\n")
                if n % 5000 == 0:
                    print(f"  {n:,} / {count:,}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return [labels, visual]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=list(DEFAULT_SEEDS), default="pilot")
    parser.add_argument("--count", type=int, default=50000)
    parser.add_argument("--seed", type=int, help="default: a fixed seed per split (val differs from train)")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="label paths are relative to this")
    parser.add_argument("--corpora", type=Path, default=CORPORA_DIR)
    parser.add_argument("--fonts-dir", type=Path, default=FONTS_DIR)
    parser.add_argument("--main-fonts", nargs="+", default=list(MAIN_FONTS), help="font file names without extension")
    parser.add_argument("--backgrounds", type=Path,
                        help="folder of real card template images (office machine only), used for half the lines")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seed = DEFAULT_SEEDS[args.split] if args.seed is None else args.seed
    backgrounds = ()
    if args.backgrounds:
        backgrounds = tuple(sorted(p for p in args.backgrounds.glob("*")
                                   if p.suffix.lower() in (".png", ".jpg", ".jpeg")))
        if not backgrounds:
            raise SystemExit(f"no images in {args.backgrounds}")

    start = time.time()
    print(f"Making {args.count:,} '{args.split}' lines, seed {seed}, {args.workers} workers")
    files = generate(args.split, args.count, seed, args.out, args.data_dir, args.corpora, args.fonts_dir,
                     tuple(args.main_fonts), backgrounds, args.workers, args.overwrite)
    print(f"Done in {time.time() - start:.0f} s. Labels: {', '.join(str(f) for f in files)}")


if __name__ == "__main__":
    main()
