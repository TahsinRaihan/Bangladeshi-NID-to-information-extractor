"""Build configs/bn_rec.yml = stock PP-OCRv5_mobile_rec.yml + configs/bn_rec.overrides.yml.

Bangla_OCR_Training_Plan.md Step 11. Output is generated and gitignored.
Needs third_party/PaddleOCR (scripts/setup_paddleocr.sh).

Merge rules:
  - dict keys in the overrides replace/extend the stock config (deep merge)
  - `_list_overrides` sets values inside lists:
      Architecture.Head.head_list[NRTRHead].max_text_length
      Eval.dataset.transforms[RecResizeImg].image_shape
  - fail loudly if an expected key is missing (the stock file may differ by version)
  - final check: Global.max_text_length <= image width / 8 - 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

STOCK = Path("third_party/PaddleOCR/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml")
OVERRIDES = Path("configs/bn_rec.overrides.yml")
OUT = Path("configs/bn_rec.yml")


def deep_merge(base: dict, override: dict) -> dict:
    raise NotImplementedError("Bangla plan Step 11")


def apply_list_overrides(cfg: dict, list_overrides: dict) -> dict:
    raise NotImplementedError("Bangla plan Step 11")


def validate(cfg: dict) -> None:
    raise NotImplementedError("Bangla plan Step 11")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, default=STOCK)
    parser.add_argument("--overrides", type=Path, default=OVERRIDES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.parse_args()
    raise NotImplementedError("Bangla plan Step 11")


if __name__ == "__main__":
    main()
