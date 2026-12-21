"""Run the whole pipeline from the command line (Execution Plan Steps 7 and 26).

One card:
  python -m nid --front front.jpg --back back.jpg

A whole split (writes one JSON line per card, the input for eval/evaluate.py):
  python -m nid --split data/real/splits/val.txt --images data/real/raw --out preds.jsonl

Output may contain personal data: write it under data/ (gitignored), never print it in shared logs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nid.config import DEFAULT_CONFIG_PATH


def run_one(front: Path, back: Path, config: Path) -> dict:
    raise NotImplementedError("Execution Plan Step 26")


def run_split(split: Path, images: Path, out: Path, config: Path) -> None:
    """Also records per-card latency for the evaluation report."""
    raise NotImplementedError("Execution Plan Step 7 / Step 26")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nid", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--front", type=Path)
    parser.add_argument("--back", type=Path)
    parser.add_argument("--split", type=Path, help="file with one card id per line")
    parser.add_argument("--images", type=Path, help="folder with <card_id>_front / _back photos")
    parser.add_argument("--out", type=Path, help="output JSON (one card) or JSONL (split)")
    args = parser.parse_args()
    if args.split:
        run_split(args.split, args.images, args.out, args.config)
    elif args.front and args.back:
        run_one(args.front, args.back, args.config)
    else:
        parser.error("give --front and --back, or --split and --images")


if __name__ == "__main__":
    main()
