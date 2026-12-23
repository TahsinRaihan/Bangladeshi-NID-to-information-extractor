"""Draw a preview sheet of the damage effects, to check by eye that they look like real photos.

Execution Plan Step 13 / Bangla plan Step 6. Rows:
  - clean
  - each effect alone, at "light" strength (left) and "heavy" strength (right)
  - random_damage at light / medium / heavy, four random samples each

The text is made up (no real card data). Needs the fonts from scripts/download_fonts.py.

Usage (inside env-paddle):
    python -m data_gen.make_degrade_preview
    python -m data_gen.make_degrade_preview --seed 7 --font data_gen/fonts/HindSiliguri-Regular.ttf
Output: data/samples/degrade_preview.png (gitignored).
"""

from __future__ import annotations

from data_gen.text_render import REPO_ROOT, enable_bangla_shaping

enable_bangla_shaping()  # must run before PIL.ImageFont is imported

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from data_gen import degrade  # noqa: E402

FONTS_DIR = REPO_ROOT / "data_gen" / "fonts"
DEFAULT_OUT = REPO_ROOT / "data" / "samples" / "degrade_preview.png"

BANGLA_LINE = "মোছাঃ মনোয়ারা বেগম, ডাকঘর: কাশিপুর - ৮২০০"
ENGLISH_LINE = "Name: MST. MONOWARA BEGUM   ID NO: 1234 567 890"
PAPER = (243, 238, 220)
INK = (30, 30, 35)
TEXT_SIZE = 34
CELL_W, CELL_H = 760, 118
LABEL_W = 270


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    if not path.exists():
        raise SystemExit(f"Font not found: {path}\nRun: python scripts/download_fonts.py")
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM)


def clean_cell(bangla_font: ImageFont.FreeTypeFont, english_font: ImageFont.FreeTypeFont) -> np.ndarray:
    """One clean card-like block: a Bangla line and an English line on cream paper."""
    cell = Image.new("RGB", (CELL_W, CELL_H), PAPER)
    draw = ImageDraw.Draw(cell)
    draw.text((16, 10), BANGLA_LINE, font=bangla_font, fill=INK)
    draw.text((16, 70), ENGLISH_LINE, font=english_font, fill=INK)
    return np.asarray(cell)


def build_rows(clean: np.ndarray, rng: np.random.Generator) -> list[tuple[str, list[np.ndarray]]]:
    rows: list[tuple[str, list[np.ndarray]]] = [("clean", [clean, clean])]
    for name in degrade.EFFECT_ORDER:
        rows.append((name, [degrade.apply_effects(clean, [name], level, text_px=TEXT_SIZE, rng=rng)
                            for level in ("light", "heavy")]))
    for level in ("light", "medium", "heavy", "light", "medium", "heavy"):
        cells, names = [], []
        for _ in range(2):
            plan = degrade.damage_plan(level, rng)
            cells.append(degrade.apply_effects(clean, plan, level, text_px=TEXT_SIZE, rng=rng))
            names.append(", ".join(plan))
        rows.append((f"random {level}\n" + "\n".join(f"{i + 1}: {n}" for i, n in enumerate(names)), cells))
    return rows


def draw_sheet(rows: list[tuple[str, list[np.ndarray]]], label_font: ImageFont.FreeTypeFont) -> Image.Image:
    gap, head = 10, 36
    width = LABEL_W + 2 * (CELL_W + gap)
    height = head + len(rows) * (CELL_H + gap)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((LABEL_W, 8), "light strength", font=label_font, fill="black")
    draw.text((LABEL_W + CELL_W + gap, 8), "heavy strength   (random rows: sample 1 | sample 2)",
              font=label_font, fill="black")
    for i, (label, cells) in enumerate(rows):
        y = head + i * (CELL_H + gap)
        draw.multiline_text((8, y + 4), label, font=label_font, fill="black", spacing=2)
        for j, cell in enumerate(cells):
            sheet.paste(Image.fromarray(cell), (LABEL_W + j * (CELL_W + gap), y))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--font", type=Path, default=FONTS_DIR / "Kalpurush.ttf", help="Bangla font")
    parser.add_argument("--english-font", type=Path, default=FONTS_DIR / "Arimo-Variable.ttf")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    clean = clean_cell(load_font(args.font, TEXT_SIZE), load_font(args.english_font, 26))
    rows = build_rows(clean, np.random.default_rng(args.seed))
    sheet = draw_sheet(rows, load_font(args.english_font, 13))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
