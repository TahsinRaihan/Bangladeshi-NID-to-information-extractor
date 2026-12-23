#!/usr/bin/env bash
# Clone PaddleOCR training source at a PINNED tag into third_party/PaddleOCR (gitignored).
# Needed for tools/train.py, tools/eval.py, tools/export_model.py and the stock configs.
# Bangla_OCR_Training_Plan.md Step 1. Works in Git Bash (Windows) and on Linux.
#
# The tag must match the installed paddleocr package (requirements/env-paddle.txt).
# We do NOT run PaddleOCR's own requirements.txt: it is unpinned and adds opencv-python,
# which clashes with our opencv-contrib/headless pair. The packages its training code
# needs (scikit-image, lmdb, shapely, pyclipper) are pinned in requirements/env-paddle.txt.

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
git clone --depth 1 --branch "$PADDLEOCR_TAG" -c advice.detachedHead=false \
  https://github.com/PaddlePaddle/PaddleOCR.git "$TARGET"

STOCK="$TARGET/configs/rec/PP-OCRv5/multi_language/devanagari_PP-OCRv5_mobile_rec.yaml"
if [ -f "$STOCK" ]; then
  echo "Done. Stock recognizer config: $STOCK"
else
  echo "WARNING: $STOCK not found. Find the matching config in this version." >&2
  exit 1
fi
