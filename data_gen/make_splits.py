"""Split real cards into train / val / test (Execution Plan Step 4).

Rules:
  - Split by CARD, not by photo. All photos of one card go into the same split.
  - test 35% (min 100 cards), val 15%, train 50%.
  - Keep the smart / old share and phone models balanced across splits (stratify).
  - Fixed random seed, so the split can be rebuilt.
  - test.txt is FROZEN once written: this script refuses to overwrite it and
    prints its sha256. Record the checksum in data/README.md.

Input:  a CSV with one row per photo: photo_id, card_id, card_type, side, phone_model
Output: data/real/splits/train.txt, val.txt, test.txt (one card_id per line, LF, UTF-8)
"""

from __future__ import annotations

import argparse
from pathlib import Path

SPLITS_DIR = Path("data/real/splits")
SHARES = {"train": 0.50, "val": 0.15, "test": 0.35}
MIN_TEST_CARDS = 100
SEED = 20261221


def load_photo_index(csv_path: Path) -> list[dict]:
    raise NotImplementedError("Execution Plan Step 4")


def split_cards(photos: list[dict], seed: int = SEED) -> dict[str, list[str]]:
    """Group photos by card_id, stratify by card_type, return card_ids per split."""
    raise NotImplementedError("Execution Plan Step 4")


def write_splits(splits: dict[str, list[str]], out_dir: Path) -> str:
    """Write the split files. Refuse to overwrite test.txt. Return test.txt sha256."""
    raise NotImplementedError("Execution Plan Step 4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True, help="photo index CSV")
    parser.add_argument("--out", type=Path, default=SPLITS_DIR)
    parser.parse_args()
    raise NotImplementedError("Execution Plan Step 4")


if __name__ == "__main__":
    main()
