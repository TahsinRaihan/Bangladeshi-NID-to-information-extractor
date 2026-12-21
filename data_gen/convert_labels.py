"""Turn CVAT / Label Studio exports into training files (Execution Plan Step 6).

Three labeling jobs come in, three kinds of files go out:

  Job A (card box + class + 4 corners on the photo)
      -> YOLOv8-pose labels for the card model
         (class cx cy w h  x1 y1 v1 ... x4 y4 v4, normalized; corners in CARD order TL, TR, BR, BL)
  Job B (field boxes on the flattened card)
      -> YOLOv8 detection labels for the field model (class ids from nid/fields.py)
  Job C (typed text per field box; address = one line per printed line)
      -> line crops + label files for the Bangla recognizer:
         data/ocr/real/images/  and  real_train.txt / real_val.txt / real_test.txt
         (path<TAB>text, UTF-8 without BOM, LF)
      -> per-card truth JSON for eval/evaluate.py

Rules:
  - Each card goes to the split listed in data/real/splits/*.txt. Never mix splits.
  - Every text label goes through nid.bangla_text.normalize() before saving.
  - Bangla digits stay Bangla, English digits stay English (as printed).
  - Flattening for job B uses nid.geometry with the job A corners.
"""

from __future__ import annotations

import argparse
from pathlib import Path

REAL_DIR = Path("data/real")
OCR_REAL_DIR = Path("data/ocr/real")


def read_export(path: Path, tool: str) -> list[dict]:
    """Read a CVAT (XML) or Label Studio (JSON) export into one record per photo."""
    raise NotImplementedError("Execution Plan Step 6")


def write_card_pose_labels(records: list[dict], out_dir: Path) -> None:
    raise NotImplementedError("Execution Plan Step 6 (job A)")


def write_field_labels(records: list[dict], out_dir: Path) -> None:
    raise NotImplementedError("Execution Plan Step 6 (job B)")


def write_text_labels(records: list[dict], out_dir: Path) -> None:
    raise NotImplementedError("Execution Plan Step 6 (job C)")


def write_truth_json(records: list[dict], out_path: Path) -> None:
    raise NotImplementedError("Execution Plan Step 6 / Step 7")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--tool", choices=["cvat", "labelstudio"], required=True)
    parser.add_argument("--job", choices=["card", "fields", "text"], required=True)
    parser.parse_args()
    raise NotImplementedError("Execution Plan Step 6")


if __name__ == "__main__":
    main()
