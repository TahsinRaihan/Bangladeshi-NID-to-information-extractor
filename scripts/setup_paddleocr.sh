#!/usr/bin/env bash
# Clone PaddleOCR training source at a PINNED tag into third_party/PaddleOCR (gitignored).
# Needed for tools/train.py, tools/eval.py, tools/export_model.py and the stock configs.
# Bangla_OCR_Training_Plan.md Step 1. Run inside env-paddle (Linux / WSL2).
#
# The tag must match the installed paddleocr package (requirements/env-paddle.txt).
# Check that the tag exists before running: https://github.com/PaddlePaddle/PaddleOCR/tags

set -euo pipefail

PADDLEOCR_TAG="${PADDLEOCR_TAG:-v3.8.0}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="$REPO_ROOT/third_party/PaddleOCR"

if [ -d "$TARGET/.git" ]; then
  echo "PaddleOCR already present at $TARGET"
  git -C "$TARGET" describe --tags
  exit 0
fi

mkdir -p "$REPO_ROOT/third_party"
git clone --depth 1 --branch "$PADDLEOCR_TAG" https://github.com/PaddlePaddle/PaddleOCR.git "$TARGET"
pip install -r "$TARGET/requirements.txt"

echo "Done. Stock recognizer config:"
ls "$TARGET/configs/rec/PP-OCRv5/" || echo "WARNING: configs/rec/PP-OCRv5 not found. Find the matching config in this version."
