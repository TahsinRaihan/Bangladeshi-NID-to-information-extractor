"""Draw a Bangla test page in every font, for a Bangla reader to check by eye.

Laptop prep Step 1 / Execution Plan Step 10 / Bangla plan Step 5.
A font is only used for training data after a Bangla reader says this page looks right for it.

The top row draws the same text WITHOUT shaping, to show what broken Bangla looks like.

Usage (inside env-paddle):
    python -m data_gen.render_test_page                       # all fonts in data_gen/fonts + Nirmala UI
    python -m data_gen.render_test_page --fonts a.ttf b.ttf   # only these fonts
Output: data/samples/render_test_page.png (gitignored; contains only made-up text).
"""

from __future__ import annotations

from data_gen.text_render import REPO_ROOT, enable_bangla_shaping

enable_bangla_shaping()  # must run before PIL.ImageFont is imported

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FONTS_DIR = REPO_ROOT / "data_gen" / "fonts"
WINDOWS_BANGLA_FONT = Path("C:/Windows/Fonts/Nirmala.ttc")
DEFAULT_OUT = REPO_ROOT / "data" / "samples" / "render_test_page.png"

# Made-up text only. Never real card data.
TEST_LINES = [
    "ক্ষ জ্ঞ ন্ত স্ট ক্ষ্ম ন্ত্র র্কি ক্যা প্র কো কৌ মোছাঃ ড় য় ৎ",   # conjunct list from the plan
    "কি কী কু কূ কৃ কে কৈ কো কৌ ক্ষি ক্ষে ক্ষৈ ক্ষো ক্ষৌ",          # vowel signs, also on a conjunct
    "র্য র্ক্ষ ক্র ক্য ঙ্ক ঞ্চ ণ্ড দ্ধ ষ্ণ হ্ম শ্র ত্ত্ব",                # reph, ra-phala, ya-phala, rare clusters
    "মোছাঃ ফাতেমা বেগম    মৃত মকবুল হোসেন    সৈয়দ আব্দুল্লাহ",        # name-like lines
    "বাসা/হোল্ডিং: ৩/১, গ্রাম/রাস্তা: শাহজাহান রোড, ডাকঘর: মোহাম্মদপুর - ১২০৭",  # address-like line
    "০১২৩৪৫৬৭৮৯    ১৯/০৩/২০২২    রক্তের গ্রুপ: B+",                  # digits and a date
]

# Fonts that use the old Bijoy encoding cannot draw Unicode text directly (see unicode_to_bijoy.py)
BIJOY_FONT_HINTS = ("mj",)

WIDTH = 1700
MARGIN = 30
TEXT_SIZE = 40
LABEL_SIZE = 22


def find_fonts(paths: list[Path] | None) -> list[Path]:
    if paths:
        return paths
    fonts = sorted(p for p in FONTS_DIR.glob("*") if p.suffix.lower() in (".ttf", ".otf", ".ttc"))
    if WINDOWS_BANGLA_FONT.exists():
        fonts.append(WINDOWS_BANGLA_FONT)
    return fonts


def is_bijoy_font(path: Path) -> bool:
    return any(path.stem.lower().endswith(hint) for hint in BIJOY_FONT_HINTS)


def missing_chars(font: ImageFont.FreeTypeFont, text: str) -> list[str]:
    """Characters the font has no glyph for (they would be drawn as empty boxes).

    Compares each character's bitmap with the font's "missing glyph" box, drawn for a
    private-use character that no Bangla font contains.
    """
    def bitmap(ch: str) -> bytes:
        img = Image.new("L", (TEXT_SIZE * 2, TEXT_SIZE * 2), 0)
        ImageDraw.Draw(img).text((0, 0), ch, font=font, fill=255)
        return img.tobytes()

    missing_box = bitmap("\ue000")
    return [ch for ch in sorted(set(text) - {" "}) if bitmap(ch) == missing_box]


def render(fonts: list[Path], out: Path) -> list[str]:
    """Draw the page. Return the names of fonts that were skipped."""
    label_font = ImageFont.load_default(size=LABEL_SIZE)
    usable = [f for f in fonts if not is_bijoy_font(f)]
    skipped = [f.name for f in fonts if is_bijoy_font(f)]
    if not usable:
        raise SystemExit("No usable Unicode Bangla fonts found.")

    line_h = int(TEXT_SIZE * 1.9)
    block_h = LABEL_SIZE + 16 + line_h * len(TEST_LINES) + 24
    height = MARGIN * 2 + block_h * (len(usable) + 1)
    page = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(page)

    y = MARGIN
    # Row 0: what NO shaping looks like (wrong on purpose), for comparison
    broken = ImageFont.truetype(str(usable[0]), TEXT_SIZE, layout_engine=ImageFont.Layout.BASIC)
    draw.text((MARGIN, y), f"WRONG ON PURPOSE (no shaping) - {usable[0].name}", font=label_font, fill="red")
    y += LABEL_SIZE + 16
    for line in TEST_LINES:
        draw.text((MARGIN, y), line, font=broken, fill="#999999")
        y += line_h
    y += 24

    for font_path in usable:
        font = ImageFont.truetype(str(font_path), TEXT_SIZE, layout_engine=ImageFont.Layout.RAQM)
        name = " ".join(font.getname())
        draw.text((MARGIN, y), f"{font_path.name} ({name})", font=label_font, fill="blue")
        missing = missing_chars(font, "".join(TEST_LINES))
        if missing:
            note = "MISSING (drawn as boxes): " + " ".join(missing)
            draw.text((WIDTH // 2, y), note, font=label_font, fill="red")
            print(f"{font_path.name}: missing {' '.join(missing)}")
        y += LABEL_SIZE + 16
        for line in TEST_LINES:
            draw.text((MARGIN, y), line, font=font, fill="black")
            y += line_h
        y += 24
        draw.line((MARGIN, y - 12, WIDTH - MARGIN, y - 12), fill="#cccccc")

    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out)
    return skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fonts", nargs="*", type=Path, help="font files (default: data_gen/fonts + Nirmala UI)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    fonts = find_fonts(args.fonts)
    skipped = render(fonts, args.out)
    print(f"Saved {args.out}")
    print(f"Fonts drawn: {len(fonts) - len(skipped)}")
    for name in skipped:
        print(f"Skipped {name}: Bijoy font, needs unicode_to_bijoy() first (Laptop prep Step 4)", file=sys.stderr)


if __name__ == "__main__":
    main()
