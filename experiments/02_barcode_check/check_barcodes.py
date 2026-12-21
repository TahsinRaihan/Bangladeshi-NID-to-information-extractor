"""Barcode survey on real back photos (Execution Plan Step 5). See README.md.

Prints only counts and field names. Never prints or logs barcode values.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def decode_one(image_path: Path) -> str | None:
    """zxing-cpp PDF417 on the full-resolution photo. None if nothing decodes."""
    raise NotImplementedError("Execution Plan Step 5")


def describe_payload(raw: str) -> dict:
    """Length, character classes, separators, guessed field layout. No values."""
    raise NotImplementedError("Execution Plan Step 5")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--side", default="back")
    parser.parse_args()
    raise NotImplementedError("Execution Plan Step 5")


if __name__ == "__main__":
    main()
