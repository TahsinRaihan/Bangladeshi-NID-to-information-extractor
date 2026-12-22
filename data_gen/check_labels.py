"""Check PaddleOCR label files before EVERY training run (Bangla plan Step 10).

Training must not start unless this passes. Checks:
  - every label character is in the dictionary (space allowed)
  - label length <= max_text_length (70)
  - no empty labels; exactly one TAB per line; no path twice in one file
  - every label is in the standard form: normalize() leaves it unchanged, and (Unicode-order
    files) no word starts with a vowel sign, which would mean a visual-order label
    (visual-order files: checked after from_visual_order, and the round trip must be exact)
  - image exists, opens, height >= 10 px
  - no BOM, no "\\r" anywhere (label files and dictionary)
  - the dictionary: one character per line, no duplicates, no blank or space line
  - no image path appears in two splits (data leak). The Unicode and visual files of one
    split (synth_pilot.txt / synth_pilot_visual.txt) share their images on purpose.

A file is treated as visual order if its name ends in "_visual.txt" (or with --visual).

Usage (inside env-paddle):
    python -m data_gen.check_labels data/ocr/synth/synth_pilot.txt data/ocr/synth/synth_val.txt
    python -m data_gen.check_labels data/ocr/synth/synth_pilot_visual.txt --dict data_gen/ben_dict_visual.txt
Exit code 0 = pass, 1 = errors found.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nid.bangla_text import from_visual_order, normalize, to_visual_order  # noqa: E402

MAX_LEN = 70
# A vowel sign (or ্ ং ঃ ঁ) at the start of a word has no letter to belong to. In a Unicode-order
# file this usually means a visual-order label was put in the wrong file.
_SIGN_STARTS_WORD = re.compile("(?:^|(?<=[ /,:(-]))[\u0981-\u0983\u09be-\u09cd\u09d7]")
MIN_HEIGHT = 10
BOM = b"\xef\xbb\xbf"


def is_visual_file(path: Path) -> bool:
    return path.stem.endswith("_visual")


def split_name(path: Path) -> str:
    """synth_pilot_visual.txt and synth_pilot.txt are the same split."""
    stem = path.stem
    return str(path.with_name(stem[:-len("_visual")] if stem.endswith("_visual") else stem))


def _raw_problems(path: Path, raw: bytes) -> list[str]:
    errors = []
    if raw.startswith(BOM):
        errors.append(f"{path}: starts with a BOM (save as UTF-8 without BOM)")
    if b"\r" in raw:
        errors.append(f"{path}: has \\r (Windows line endings); use LF only")
    return errors


def read_dictionary(path: Path) -> tuple[set[str], list[str]]:
    """(characters, errors)"""
    raw = path.read_bytes()
    errors = _raw_problems(path, raw)
    lines = raw.decode("utf-8").lstrip("\ufeff").replace("\r", "").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for n, ch in enumerate(lines, 1):
        if ch == "":
            errors.append(f"{path}:{n}: blank line")
        elif ch == " ":
            errors.append(f"{path}:{n}: space line (use_space_char: true adds the space)")
        elif len(ch) != 1:
            errors.append(f"{path}:{n}: {ch!r} is not one character")
    for ch, count in Counter(lines).items():
        if count > 1:
            errors.append(f"{path}: {ch!r} appears {count} times")
    return set(lines), errors


def check_file(label_file: Path, data_dir: Path, dict_chars: set[str], max_len: int = MAX_LEN,
               visual: bool | None = None, check_images: bool = True) -> list[str]:
    """Return a list of error messages (empty = OK)."""
    visual = is_visual_file(label_file) if visual is None else visual
    raw = label_file.read_bytes()
    errors = _raw_problems(label_file, raw)
    seen: set[str] = set()
    for n, line in enumerate(raw.decode("utf-8").lstrip("\ufeff").replace("\r", "").split("\n"), 1):
        if line == "":
            continue
        where = f"{label_file}:{n}"
        if line.count("\t") != 1:
            errors.append(f"{where}: needs exactly one TAB, has {line.count(chr(9))}")
            continue
        path, label = line.split("\t")
        if path in seen:
            errors.append(f"{where}: {path} is listed twice")
        seen.add(path)

        if not label.strip():
            errors.append(f"{where}: empty label")
            continue
        if len(label) > max_len:
            errors.append(f"{where}: label has {len(label)} characters (max {max_len})")
        unknown = sorted(set(label) - dict_chars - {" "})
        if unknown:
            errors.append(f"{where}: not in dictionary: {' '.join(repr(c) for c in unknown)}")
        text = from_visual_order(label) if visual else label
        if not visual and _SIGN_STARTS_WORD.search(label):
            errors.append(f"{where}: a word starts with a vowel sign (visual-order label?): {label!r}")
        if normalize(text) != text:
            errors.append(f"{where}: label is not normalized: {label!r}")
        elif visual and to_visual_order(text) != label:
            errors.append(f"{where}: visual-order round trip fails: {label!r}")

        if check_images:
            img_path = data_dir / path
            try:
                with Image.open(img_path) as img:
                    if img.height < MIN_HEIGHT:
                        errors.append(f"{where}: image is only {img.height} px tall: {path}")
            except FileNotFoundError:
                errors.append(f"{where}: image not found: {img_path}")
            except OSError as e:
                errors.append(f"{where}: image does not open: {path} ({e})")
    return errors


def read_paths(label_file: Path) -> set[str]:
    with open(label_file, encoding="utf-8") as f:
        return {line.split("\t", 1)[0] for line in f if "\t" in line}


def check_no_overlap(label_files: list[Path]) -> list[str]:
    """No image path in two different splits (the Unicode/visual pair of one split is fine)."""
    groups: dict[str, set[str]] = {}
    for f in label_files:
        groups.setdefault(split_name(f), set()).update(read_paths(f))
    errors = []
    names = sorted(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = groups[a] & groups[b]
            if both:
                errors.append(f"{len(both)} images are in both {a} and {b}, e.g. {sorted(both)[0]}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="+", type=Path)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "ocr")
    parser.add_argument("--dict", type=Path, default=REPO_ROOT / "data_gen" / "ben_dict.txt")
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--visual", action="store_true", help="treat every file as visual order")
    parser.add_argument("--skip-images", action="store_true", help="don't open the images (faster)")
    parser.add_argument("--show", type=int, default=20, help="how many errors to print")
    args = parser.parse_args()

    if not args.dict.exists():
        sys.exit(f"Dictionary not found: {args.dict}\nBuild it: python -m data_gen.build_dict <label files>")
    dict_chars, errors = read_dictionary(args.dict)
    for f in args.labels:
        file_errors = check_file(f, args.data_dir, dict_chars, args.max_len,
                                 True if args.visual else None, not args.skip_images)
        print(f"{f}: {'OK' if not file_errors else f'{len(file_errors)} errors'}")
        errors += file_errors
    errors += check_no_overlap(args.labels)

    for e in errors[:args.show]:
        print("  " + e)
    if len(errors) > args.show:
        print(f"  ... and {len(errors) - args.show} more")
    print("PASS" if not errors else f"FAIL: {len(errors)} errors")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
