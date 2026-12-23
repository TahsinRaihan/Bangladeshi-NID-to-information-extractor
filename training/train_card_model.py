"""Train the YOLOv8-pose card model: class + 4 corners (Execution Plan Step 14).

Run in env-yolo. Data: synthetic scenes + real train photos (repeated x5), val on REAL val.
Checks on real val: class >= 99%, corner error <= 1% of card width, upright after flattening >= 99.5%.
"""

from __future__ import annotations

import argparse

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
    args = parser.parse_args()

    from ultralytics import YOLO  # imported here so the repo works without ultralytics installed

    YOLO(args.model).train(data=args.data, project="runs/card_pose", name=args.name, **TRAIN_ARGS)


if __name__ == "__main__":
    main()
