"""Generate synthetic Bangla text-line images + PaddleOCR labels (Bangla plan Step 6).

Text mix: names 30%, address lines 30%, short fields 10%, coverage text 15%, hard cases 15%.
Fonts: 70% main fonts, 30% others. Text height 24-64 px. Backgrounds from card templates.
Crop jitter: padding 0-10 px, 10% cut 1-3 px into text, rotation +-3 deg.
Damage: ~20% clean, rest 1-4 effects from data_gen/degrade.py.

Labels: raw -> normalize() -> to_visual_order() (if enabled) -> write.
Max label length 70 characters (cut address lines at a comma/space).
Label file: "images/<id>.jpg<TAB>label", UTF-8 no BOM, LF.

Counts: pilot 50,000; full 400,000; synthetic val 5,000 (different seed).
"""

from __future__ import annotations

import argparse

MAX_LABEL_LEN = 70


def write_label_line(f, rel_path: str, label: str) -> None:
    """f must be opened with encoding='utf-8', newline='\\n'."""
    if "\t" in label or "\n" in label or "\r" in label:
        raise ValueError(f"label contains TAB/newline: {rel_path}")
    f.write(f"{rel_path}\t{label}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/ocr/synth")
    parser.add_argument("--count", type=int, default=50000)
    parser.add_argument("--split", choices=["pilot", "train", "val", "hard"], default="pilot")
    parser.add_argument("--visual-order", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.parse_args()
    raise NotImplementedError("Bangla plan Step 6")


if __name__ == "__main__":
    main()
