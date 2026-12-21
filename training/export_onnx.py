"""Export all models to ONNX and check parity (Execution Plan Step 18).

  YOLOv8:   yolo export model=... format=onnx imgsz=640|1024 opset=17   (env-yolo)
  PaddleOCR: tools/export_model.py -> paddle2onnx --opset_version 14     (env-paddle)
             for: Bangla rec, English rec, PP-OCRv5 text detection

Parity check on 500 real val images: boxes within 1 px, text identical >= 99.9%.
"""

from __future__ import annotations

import argparse


def export_yolo(weights: str, imgsz: int, out: str) -> None:
    raise NotImplementedError("Execution Plan Step 18")


def export_paddle(config: str, weights: str, out_dir: str, onnx_path: str) -> None:
    raise NotImplementedError("Execution Plan Step 18")


def parity_check(original: str, onnx_path: str, samples: str) -> dict:
    raise NotImplementedError("Execution Plan Step 18")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["card", "fields", "bn_rec", "en_rec", "text_det"])
    parser.parse_args()
    raise NotImplementedError("Execution Plan Step 18")


if __name__ == "__main__":
    main()
