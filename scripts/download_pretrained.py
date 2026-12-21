"""Download the pretrained starting models ONCE and pin them (Execution Plan Step 3).

Everything lands in models/pretrained/ (gitignored, back it up).
After a download, write the exact name, version, link and date into models/MODELS.md.
Production must never download models at runtime.

  Model                                   Env         Used for
  yolov8s-pose.pt                         env-yolo    card + 4 corners (Step 14)
  yolov8s.pt                              env-yolo    field boxes (Step 15)
  PaddleOCR English recognizer            env-paddle  English fields, used as is (Step 17)
    (the one PaddleOCR(lang="en") loads; read the exact name from its log)
  PP-OCRv5 mobile text detection          env-paddle  address line split (Step 22)
  devanagari_PP-OCRv5_mobile_rec          env-paddle  Bangla recognizer starting weights (Bangla plan Step 2)
    TRAINING weights (.pdparams), not the inference model. Fallback: PP-OCRv5_mobile_rec

Usage (later, not yet):
  python scripts/download_pretrained.py yolo      # in env-yolo
  python scripts/download_pretrained.py paddle    # in env-paddle
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRETRAINED_DIR = REPO_ROOT / "models" / "pretrained"

YOLO_WEIGHTS = ("yolov8s-pose.pt", "yolov8s.pt")

PADDLE_MODELS = {
    "en_rec": "English recognizer loaded by PaddleOCR(lang='en') (check the log for its name)",
    "text_det": "PP-OCRv5_mobile_det",
    "bn_rec_start": "devanagari_PP-OCRv5_mobile_rec (training weights .pdparams)",
}


def download_yolo(out_dir: Path) -> None:
    """Fetch the Ultralytics weights into out_dir and print their sha256."""
    raise NotImplementedError("Execution Plan Step 3")


def download_paddle(out_dir: Path) -> None:
    """Fetch the PaddleOCR models into out_dir/<name>/ and print their sha256."""
    raise NotImplementedError("Execution Plan Step 3")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", choices=["yolo", "paddle"])
    parser.add_argument("--out", type=Path, default=PRETRAINED_DIR)
    args = parser.parse_args()
    if args.group == "yolo":
        download_yolo(args.out)
    else:
        download_paddle(args.out)


if __name__ == "__main__":
    main()
