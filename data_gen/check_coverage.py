"""Character and conjunct coverage check (Bangla plan Step 10).

Pass rule:
  - every Bangla character appears >= 2,000 times in the training labels
  - every conjunct that appears in the corpus appears >= 200 times
If it fails, generate more coverage/hard lines and run again.
"""

from __future__ import annotations

import argparse
from pathlib import Path

MIN_CHAR_COUNT = 2000
MIN_CONJUNCT_COUNT = 200


def count_chars(label_files: list[Path]) -> dict[str, int]:
    raise NotImplementedError("Bangla plan Step 10")


def count_conjuncts(label_files: list[Path]) -> dict[str, int]:
    """A conjunct = consonant (+ ়) followed by one or more '্ + consonant (+ ়)'."""
    raise NotImplementedError("Bangla plan Step 10")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpora"))
    parser.parse_args()
    raise NotImplementedError("Bangla plan Step 10")


if __name__ == "__main__":
    main()
