"""Cut Bangla crops from synthetic cards using the TRAINED YOLO field model (Bangla plan Step 7a).

Needs the field model (Execution Plan Step 15). Address boxes are split into lines with the
PP-OCRv5 text detector, exactly like the live pipeline. Label = the text the card generator
drew in that field (matched by box position). Skip crops where the predicted box misses part
of the true box.

Output: data/ocr/yolo_crops/images + yolo_train.txt (50,000 lines).
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", default="data/synthetic/yolo_fields")
    parser.add_argument("--field-model", default="models/fields_v1.onnx")
    parser.add_argument("--out", default="data/ocr/yolo_crops")
    parser.add_argument("--count", type=int, default=50000)
    parser.add_argument("--visual-order", action="store_true")
    parser.parse_args()
    raise NotImplementedError("Bangla plan Step 7a")


if __name__ == "__main__":
    main()
