"""Bangla recognizer evaluation on line crops (Bangla_OCR_Training_Plan.md Steps 13-17).

Our own scoring, independent of Paddle's training "acc":
  1. run the model on a label file (e.g. data/ocr/real/real_val.txt)
  2. prediction -> from_visual_order() (if used) -> normalize(); truth -> normalize()
  3. report CER, exact match, per text type (names / address / dates)
  4. separate score on lines containing ি ে ৈ ো ৌ
  5. top-30 character confusion table (feeds Stage 4)
"""

from __future__ import annotations

import argparse


def confusion_table(pairs: list[tuple[str, str]], top: int = 30) -> list[tuple[str, str, int]]:
    """Most common (truth_char, predicted_char, count) substitutions/deletions/insertions."""
    raise NotImplementedError("Bangla plan Step 16")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dict", default="data_gen/ben_dict.txt")
    parser.add_argument("--visual-order", action="store_true")
    parser.add_argument("--out", default="eval/reports/bn_rec_eval.md")
    parser.parse_args()
    raise NotImplementedError("Bangla plan Steps 13-17")


if __name__ == "__main__":
    main()
