"""Train the YOLOv8 field model on flat 1600 x 1009 cards (Execution Plan Step 15).

Run in env-yolo. Data: synthetic flat cards + real train cards (repeated x5), val on REAL val.
Checks on real val: mAP@0.5 >= 0.98 per text field, recall >= 99.5% for nid_no and dob,
boxes do not cut off text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# Absolute, so Ultralytics does not nest a relative project under runs/detect/ (it would give
# runs/detect/runs/fields/...). Weights land at runs/fields/<name>/weights/best.pt.
RUNS = Path(__file__).resolve().parent.parent / "runs" / "fields"

TRAIN_ARGS = dict(
    imgsz=1024,        # text boxes are small
    epochs=120,
    batch=16,
    patience=30,
    fliplr=0.0,
    flipud=0.0,
    mosaic=0.0,        # card layout is useful information
    degrees=3,         # tolerate small flattening errors
    translate=0.05,
    scale=0.15,
    hsv_v=0.5,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/pretrained/yolov8s/yolov8s.pt")
    parser.add_argument("--data", default="configs/fields.yaml")
    parser.add_argument("--name", default="fields_v1")
    # smoke-test overrides (GPU day: --data data/synthetic_test/<set>/data.yaml --epochs 1 --name smoke)
    parser.add_argument("--epochs", type=int, help=f"default {TRAIN_ARGS['epochs']}")
    parser.add_argument("--batch", type=int, help=f"default {TRAIN_ARGS['batch']}")
    parser.add_argument("--imgsz", type=int, help=f"default {TRAIN_ARGS['imgsz']}")
    parser.add_argument("--device", help="e.g. 0 for the first GPU, cpu; default: Ultralytics picks")
    parser.add_argument("--workers", type=int, help="data loader workers (0 if Windows hangs)")
    args = parser.parse_args()

    from ultralytics import YOLO

    overrides = {k: v for k, v in vars(args).items()
                 if k in ("epochs", "batch", "imgsz", "device", "workers") and v is not None}
    YOLO(args.model).train(data=args.data, project=str(RUNS), name=args.name, **{**TRAIN_ARGS, **overrides})


if __name__ == "__main__":
    main()
