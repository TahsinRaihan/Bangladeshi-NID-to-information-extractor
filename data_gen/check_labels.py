"""Check PaddleOCR label files before EVERY training run (Bangla plan Step 10).

Training must not start unless this passes. Checks:
  - every label character is in ben_dict.txt (space allowed)
  - label length <= max_text_length (70)
  - no empty labels; exactly one TAB per line
  - image exists, opens, height >= 10 px
  - no BOM, no "\\r" anywhere (label files and dictionary)
  - no image path appears in two splits (data leak)
"""

from __future__ import annotations

import argparse
from pathlib import Path


def check_file(label_file: Path, data_dir: Path, dict_chars: set[str], max_len: int) -> list[str]:
    """Return a list of error messages (empty = OK)."""
    raise NotImplementedError("Bangla plan Step 10")


def check_no_overlap(label_files: list[Path]) -> list[str]:
    raise NotImplementedError("Bangla plan Step 10")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ocr"))
    parser.add_argument("--dict", type=Path, default=Path("data_gen/ben_dict.txt"))
    parser.add_argument("--max-len", type=int, default=70)
    parser.parse_args()
    raise NotImplementedError("Bangla plan Step 10")


if __name__ == "__main__":
    main()
