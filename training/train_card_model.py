"""Train the YOLOv8-pose card model: class + 4 corners (Execution Plan Step 14).

Run in env-yolo. Data: synthetic scenes + real train photos (repeated x5), val on REAL val.
Checks on real val: class >= 99%, corner error <= 1% of card width, upright after flattening >= 99.5%.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# Absolute, so Ultralytics does not nest a relative project under runs/pose/ (it would give
# runs/pose/runs/card_pose/...). Weights land at runs/card_pose/<name>/weights/best.pt.
RUNS = Path(__file__).resolve().parent.parent / "runs" / "card_pose"

TRAIN_ARGS = dict(
    imgsz=640,
    epochs=150,
    batch=32,
    patience=30,
    fliplr=0.0,        # a mirrored card does not exist
    flipud=0.0,
    degrees=180,       # learn upside-down and sideways cards
    perspective=0.0005,
    mosaic=0.5,
    hsv_v=0.5,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/pretrained/yolov8s-pose/yolov8s-pose.pt")
    parser.add_argument("--data", default="configs/card_pose.yaml")
    parser.add_argument("--name", default="card_pose_v1")
    # smoke-test overrides (GPU day: --data data/synthetic_test/<set>/data.yaml --epochs 1 --name smoke)
    parser.add_argument("--epochs", type=int, help=f"default {TRAIN_ARGS['epochs']}")
    parser.add_argument("--batch", type=int, help=f"default {TRAIN_ARGS['batch']}")
    parser.add_argument("--imgsz", type=int, help=f"default {TRAIN_ARGS['imgsz']}")
    parser.add_argument("--device", help="e.g. 0 for the first GPU, cpu; default: Ultralytics picks")
    parser.add_argument("--workers", type=int, help="data loader workers (0 if Windows hangs)")
    args = parser.parse_args()

    from ultralytics import YOLO  # imported here so the repo works without ultralytics installed

    overrides = {k: v for k, v in vars(args).items()
                 if k in ("epochs", "batch", "imgsz", "device", "workers") and v is not None}
    YOLO(args.model).train(data=args.data, project=str(RUNS), name=args.name, **{**TRAIN_ARGS, **overrides})


if __name__ == "__main__":
    main()
