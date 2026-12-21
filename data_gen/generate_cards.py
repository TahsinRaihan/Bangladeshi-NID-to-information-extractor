"""Generate synthetic NID card images + YOLO labels (Execution Plan Step 12).

For each image:
  1. Pick a template (data_gen/templates/*.json + .png) and fill fields with fake data.
  2. Add fake portrait, scribble signature, and a REAL decodable PDF417 barcode.
  3. Save the flat card + field boxes      -> data/synthetic/yolo_fields  (field model)
  4. Paste on a background with tilt/rotation -> data/synthetic/yolo_card (card model, 4 corners)
  5. Damage (30% light / 50% medium / 20% heavy) via data_gen/degrade.py
  Also saves the true text per field (used later by cut_yolo_crops.py).

Counts: 8,000 scenes + 8,000 flat cards (2,000 per class), plus 500 val each.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", default="data_gen/templates")
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--per-class", type=int, default=2000)
    parser.add_argument("--val-per-class", type=int, default=125)
    parser.add_argument("--seed", type=int, default=0)
    parser.parse_args()
    raise NotImplementedError("Execution Plan Step 12")


if __name__ == "__main__":
    main()
