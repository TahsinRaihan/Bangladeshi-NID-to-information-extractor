"""Draw Bangla test pages, one image per font, for a Bangla reader to check by eye.

Laptop prep Step 1 / Execution Plan Step 10 / Bangla plan Step 5.
A font is only used for training data after a Bangla reader says its page looks right.

Each page has two parts:
  A. Letter check: alphabet, conjuncts, phalas, normalization pairs, punctuation, digits, A-Z.
     Catches font bugs. Missing characters are listed in red at the top.
  B. Card-like samples: names from all communities, addresses, back-of-card text, English fields.
     Shows how real card lines look in this font.
Plus 00_no_shaping.png: the same Part A drawn WITHOUT shaping, to show what broken Bangla looks like.

All text is made up or is printed card wording. Never real card data, never real people's names.
The test page needs one example of each shape; the long name/address lists for training live in
data_gen/corpora/seeds/ (Laptop prep Step 3).

Usage (inside env-paddle):
    python -m data_gen.render_test_page                       # all fonts in data_gen/fonts + Nirmala UI
    python -m data_gen.render_test_page --fonts a.ttf b.ttf   # only these fonts
Output: data/samples/render_test/<font>.png (gitignored).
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
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "samples" / "render_test"

PART_A = [
    # Alphabet
    "অ আ ই ঈ উ ঊ ঋ এ ঐ ও ঔ   ং ঃ ঁ   ।",
    "ক খ গ ঘ ঙ চ ছ জ ঝ ঞ ট ঠ ড ঢ ণ ত থ দ ধ ন",
    "প ফ ব ভ ম য র ল শ ষ স হ ড় ঢ় য় ৎ",
    # Vowel signs (also on a conjunct, and the ones that change the letter's shape)
    "কি কী কু কূ কৃ কে কৈ কো কৌ ক্ষি ক্ষে ক্ষৈ ক্ষো ক্ষৌ",
    "রু রূ শু হু হৃ গু ত্রু ন্তু স্তু ব্যা র্তি র্কো চাঁদ হঠাৎ",
    # Conjuncts
    "ক্ষ জ্ঞ ন্ত স্ট ক্ষ্ম ন্ত্র র্কি ক্যা প্র কো কৌ মোছাঃ ড় য় ৎ",          # list from the plan
    "ঞ্জ ঙ্গ ট্ট ন্দ ন্ধ ষ্ট ষ্ঠ স্থ ন্ম প্ত ম্প ব্দ দ্দ ত্ত ন্ন ল্ল ম্ম ব্র হ্ম",
    "র্য র্ক্ষ ক্র ক্য ঙ্ক ঞ্চ ণ্ড দ্ধ ষ্ণ শ্র ত্ত্ব র্তৃ",                     # reph, ra/ya-phala, rare
    "ন্ত্র স্ত্র ন্দ্র স্প্র ঞ্জ্র ঙ্ক্ষ ক্ষ্ম",                                # triple clusters
    # Phalas: ba, la, ma, na
    "স্ব শ্ব দ্ব জ্ব ত্ব ন্ব ল্ব   ক্ল গ্ল প্ল ব্ল শ্ল স্ল   ন্ম স্ম ক্ম   গ্ন স্ন হ্ন হ্ণ",
    "জন্মস্থান স্বাক্ষর বিশ্বাস দ্বিতীয় আলহাজ্ব স্মৃতি বিপ্লব আকাঙ্ক্ষা কর্তৃপক্ষ",
    # Same letter stored two ways: must look the same (that's why we normalize, Step 2)
    "এক অক্ষর: \u09df \u09dc \u09dd \u09ce    দুই অক্ষর: \u09af\u09bc \u09a1\u09bc \u09a2\u09bc \u09a4\u09cd\u200d",
    "হঠা\u09ce = হঠা\u09a4\u09cd\u200d    মোসাম্ম\u09ce = মোসাম্ম\u09a4\u09cd\u200d",
    # Punctuation, visible hasant, digits
    "ডি'কস্তা  আল-মামুন  (চট্টগ্রাম)  ছাইফুল্লাহ্  ৪৫/এ, গ-১২/৪।",
    "০১২৩৪৫৬৭৮৯   ১৯/০৩/২০২২   ১২০৭",
    # English
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ   0123456789",
    "abcdefghijklmnopqrstuvwxyz   ( ) ' - / : , . +",
]

PART_B = [
    # Old NID front (invented names)
    "নাম: মোঃ তানভীর আহমেদ    পিতা: মৃত খন্দকার আব্দুর রহমান",
    "নাম: মোসাম্মৎ জান্নাতুল ফেরদৌস    মাতা: মোছাঃ আয়েশা আক্তার",
    "নাম: শ্রী সুব্রত চক্রবর্তী    পিতা: শ্রী প্রদীপ ভট্টাচার্য",
    "নাম: মেরি এলিজাবেথ ডি'কস্তা    স্বামী: জন পিটার রোজারিও",
    "নাম: অং চিং মারমা    পিতা: মং থুই তঞ্চঙ্গ্যা",
    # Back: addresses
    "বাসা/হোল্ডিং: ৪৫/এ, গ্রাম/রাস্তা: কাজী নজরুল ইসলাম এভিনিউ, ডাকঘর: তেজগাঁও - ১২১৫, "
    "ঢাকা উত্তর সিটি কর্পোরেশন, ঢাকা",
    "গ্রাম/রাস্তা: ব্রাহ্মণপাড়া, ডাকঘর: কসবা - ৩৪৬০, ব্রাহ্মণবাড়িয়া",
    "গ্রাম/রাস্তা: লক্ষ্মীপুর, ডাকঘর: চন্দ্রগঞ্জ - ৩৭০৮, সদর, লক্ষ্মীপুর",
    # Back: other fields and printed text
    "রক্তের গ্রুপ / Blood Group: AB+    জন্মস্থান: নারায়ণগঞ্জ",
    "প্রদানের তারিখ: ১৭/০১/২০২২    প্রদানকারী কর্তৃপক্ষের স্বাক্ষর",
    "এই কার্ডটি গণপ্রজাতন্ত্রী বাংলাদেশ সরকারের সম্পত্তি।",
    "কার্ডটি ব্যবহারকারী ব্যতীত অন্য কোথাও পাওয়া গেলে নিকটস্থ পোস্ট অফিসে জমা দেবার জন্য অনুরোধ করা হলো।",
    # English fields (old and smart cards; smart NID number is printed with spaces)
    "Name: MD. TANVIR AHMED    Date of Birth: 04 Oct 1988",
    "NID No: 123 456 7890    ID NO: 19882694812345678",
    "Place of Birth: CHATTAGRAM    Blood Group: B+    Issue Date: 15 Jan 2021",
]

# Fonts that use the old Bijoy encoding (SutonnyMJ ...) draw text converted by unicode_to_bijoy.py
BIJOY_FONT_HINTS = ("mj",)

WIDTH = 1700
MARGIN = 30
TEXT_SIZE = 40
LABEL_SIZE = 22
LINE_H = int(TEXT_SIZE * 1.9)
LABEL_H = LABEL_SIZE + 16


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
    private-use character that no Bangla font contains. Invisible characters (ZWJ, ZWNJ) are skipped.
    """
    def bitmap(ch: str) -> bytes:
        img = Image.new("L", (TEXT_SIZE * 2, TEXT_SIZE * 2), 0)
        ImageDraw.Draw(img).text((0, 0), ch, font=font, fill=255)
        return img.tobytes()

    missing_box = bitmap("\ue000")
    invisible = {" ", "\u200c", "\u200d"}
    return [ch for ch in sorted(set(text) - invisible) if bitmap(ch) == missing_box]


def wrap(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """Break a line at spaces so it fits the page."""
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        if current and font.getlength(candidate) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    return [*lines, current]


def missing_note(missing: list[str], label_font: ImageFont.FreeTypeFont) -> list[str]:
    """Red warning text listing missing characters, wrapped to fit the page width."""
    if not missing:
        return []
    return wrap("MISSING (drawn as boxes): " + " ".join(missing), label_font, WIDTH - 2 * MARGIN)


def draw_page(title: str, font: ImageFont.FreeTypeFont, sections: list[tuple[str, list[str]]],
              note: list[str], color: str, out: Path) -> None:
    label_font = ImageFont.load_default(size=LABEL_SIZE)
    max_w = WIDTH - 2 * MARGIN
    wrapped = [(heading, [part for line in lines for part in wrap(line, font, max_w)]) for heading, lines in sections]
    height = MARGIN * 2 + LABEL_H * (1 + len(note)) + sum(LABEL_H + LINE_H * len(ls) + 24 for _, ls in wrapped)

    page = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(page)
    y = MARGIN
    draw.text((MARGIN, y), title, font=label_font, fill="blue" if color == "black" else "red")
    y += LABEL_H
    for note_line in note:
        draw.text((MARGIN, y), note_line, font=label_font, fill="red")
        y += LABEL_H
    for heading, lines in wrapped:
        draw.line((MARGIN, y + 4, WIDTH - MARGIN, y + 4), fill="#cccccc")
        draw.text((MARGIN, y + 8), heading, font=label_font, fill="#666666")
        y += LABEL_H
        for line in lines:
            draw.text((MARGIN, y), line, font=font, fill=color)
            y += LINE_H
        y += 24

    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out)


def bijoy_sections(sections: list[tuple[str, list[str]]]) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """Convert every line to Bijoy. Lines Bijoy cannot draw are left out and listed (A3 = Part A, line 3)."""
    from data_gen.unicode_to_bijoy import can_draw_in_bijoy, unicode_to_bijoy

    converted, left_out = [], []
    for heading, lines in sections:
        keep = []
        for n, line in enumerate(lines, 1):
            if can_draw_in_bijoy(line):
                keep.append(unicode_to_bijoy(line))
            else:
                left_out.append(f"{heading[0]}{n}")
        converted.append((heading + " (converted to Bijoy)", keep))
    return converted, left_out


def render_bijoy_font(font_path: Path, sections: list[tuple[str, list[str]]], out_dir: Path) -> None:
    label_font = ImageFont.load_default(size=LABEL_SIZE)
    font = ImageFont.truetype(str(font_path), TEXT_SIZE, layout_engine=ImageFont.Layout.RAQM)
    converted, left_out = bijoy_sections(sections)
    note = wrap("Bijoy font: lines with English letters or forms Bijoy cannot hold are left out: "
                + " ".join(left_out), label_font, WIDTH - 2 * MARGIN) if left_out else []
    missing = missing_chars(font, "".join(line for _, lines in converted for line in lines))
    note += missing_note(missing, label_font)
    draw_page(f"{font_path.name} ({' '.join(font.getname())})", font, converted, note, "black",
              out_dir / f"{font_path.stem}.png")
    status = f"missing {' '.join(missing)}" if missing else "no missing characters"
    print(f"{font_path.name}: Bijoy font, {len(left_out)} lines left out, {status}")


def render(fonts: list[Path], out_dir: Path) -> list[str]:
    """Draw one page per font plus the no-shaping reference. Return the names of skipped fonts."""
    label_font = ImageFont.load_default(size=LABEL_SIZE)
    usable = [f for f in fonts if not is_bijoy_font(f)]
    bijoy = [f for f in fonts if is_bijoy_font(f)]
    skipped: list[str] = []
    if not usable:
        raise SystemExit("No usable Unicode Bangla fonts found.")

    all_text = "".join(PART_A + PART_B)
    sections = [("A. Letter check", PART_A), ("B. Card-like samples", PART_B)]

    broken = ImageFont.truetype(str(usable[0]), TEXT_SIZE, layout_engine=ImageFont.Layout.BASIC)
    draw_page(f"WRONG ON PURPOSE (no shaping) - {usable[0].name}. Use only to compare.",
              broken, sections[:1], [], "#999999", out_dir / "00_no_shaping.png")

    for font_path in usable:
        font = ImageFont.truetype(str(font_path), TEXT_SIZE, layout_engine=ImageFont.Layout.RAQM)
        missing = missing_chars(font, all_text)
        title = f"{font_path.name} ({' '.join(font.getname())})"
        draw_page(title, font, sections, missing_note(missing, label_font), "black",
                  out_dir / f"{font_path.stem}.png")
        status = f"missing {' '.join(missing)}" if missing else "no missing characters"
        print(f"{font_path.name}: {status}")
    for font_path in bijoy:
        render_bijoy_font(font_path, sections, out_dir)
    return skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fonts", nargs="*", type=Path, help="font files (default: data_gen/fonts + Nirmala UI)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    fonts = find_fonts(args.fonts)
    skipped = render(fonts, args.out_dir)
    print(f"Saved pages in {args.out_dir}")
    for name in skipped:
        print(f"Skipped {name}", file=sys.stderr)


if __name__ == "__main__":
    main()
