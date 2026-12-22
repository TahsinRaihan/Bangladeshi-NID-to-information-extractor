"""Make review pages for the Bangla reader's 100-line check (Laptop prep Step 6).

Picks random lines from a label file and shows each image with its label typed under it
(in a clean font), numbered. The reader checks that every label says exactly what the image
shows, and writes down the numbers that are wrong.

Use the Unicode-order label file (synth_<split>.txt), not the visual one.

Usage (inside env-paddle):
    python -m data_gen.make_strip_review data/ocr/synth/synth_pilot.txt
    python -m data_gen.make_strip_review data/ocr/synth/synth_pilot.txt --count 100 --per-page 25
Output: data/samples/strip_review/page_01.png ... (gitignored), plus review_list.tsv with the picks.
"""

from __future__ import annotations

from data_gen.text_render import REPO_ROOT, enable_bangla_shaping

enable_bangla_shaping()  # must run before PIL.ImageFont is imported

import argparse  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FONTS_DIR = REPO_ROOT / "data_gen" / "fonts"
DEFAULT_OUT = REPO_ROOT / "data" / "samples" / "strip_review"
PAGE_W = 1400
MAX_IMG_H = 70
MAX_IMG_W = PAGE_W - 80


def read_labels(path: Path) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t", 1)) for line in f if line.strip()]


def fit(img: Image.Image) -> Image.Image:
    scale = min(MAX_IMG_H / img.height, MAX_IMG_W / img.width, 2.0)
    return img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))))


def draw_page(items: list[tuple[int, Image.Image, str]], font: ImageFont.FreeTypeFont,
              small: ImageFont.FreeTypeFont) -> Image.Image:
    row_h = MAX_IMG_H + 52
    page = Image.new("RGB", (PAGE_W, 20 + row_h * len(items)), "white")
    draw = ImageDraw.Draw(page)
    for r, (number, img, label) in enumerate(items):
        y = 10 + r * row_h
        draw.text((8, y + 4), f"{number:>3}", font=small, fill=(120, 120, 120))
        page.paste(img, (60, y))
        draw.text((60, y + MAX_IMG_H + 6), label, font=font, fill=(0, 0, 160))
        draw.line((0, y + row_h - 4, PAGE_W, y + row_h - 4), fill=(220, 220, 220))
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path, help="synth_<split>.txt (Unicode order)")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "ocr")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--per-page", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--font", type=Path, default=FONTS_DIR / "Kalpurush.ttf")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = read_labels(args.labels)
    picks = random.Random(args.seed).sample(rows, min(args.count, len(rows)))
    font = ImageFont.truetype(str(args.font), 30, layout_engine=ImageFont.Layout.RAQM)
    small = ImageFont.truetype(str(args.font), 20, layout_engine=ImageFont.Layout.RAQM)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "review_list.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("number\tpath\tlabel\n")
        for n, (path, label) in enumerate(picks, 1):
            f.write(f"{n}\t{path}\t{label}\n")

    for p in range(0, len(picks), args.per_page):
        items = [(n + 1, fit(Image.open(args.data_dir / path).convert("RGB")), label)
                 for n, (path, label) in enumerate(picks[p:p + args.per_page], start=p)]
        page = draw_page(items, font, small)
        page.save(args.out / f"page_{p // args.per_page + 1:02d}.png")
    print(f"Saved {-(-len(picks) // args.per_page)} pages in {args.out}")


if __name__ == "__main__":
    main()
