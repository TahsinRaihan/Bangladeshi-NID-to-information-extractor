#!/usr/bin/env bash
# Bangla recognizer training stages (Bangla_OCR_Training_Plan.md Steps 12-16).
# Run in env-paddle from the repo root, after:
#   1. scripts/setup_paddleocr.sh
#   2. python training/make_bn_rec_config.py   (and --visual, which writes configs/bn_rec_visual.yml)
#   3. python -m data_gen.build_dict ... (both dictionaries) and python -m data_gen.check_labels ... (must pass)
#   4. smoke only: python -m data_gen.make_smoke_set
#
# Usage: [LABELS=visual] training/train_bn_rec.sh smoke|pilot|main|finetune [extra -o overrides]
#   LABELS=visual uses the visual-order labels (*_visual.txt) with configs/bn_rec_visual.yml,
#   in EVERY stage, and saves to output/bn_rec_<stage>_visual (main: output/bn_rec_visual).
#   Windows: run in Git Bash with the env's python first on PATH.
#   If data loading hangs on Windows, add: Train.loader.num_workers=0 Eval.loader.num_workers=0

set -euo pipefail

STAGE="${1:?usage: train_bn_rec.sh smoke|pilot|main|finetune}"
shift || true

PADDLE="third_party/PaddleOCR"
CFG="configs/bn_rec.yml"
SUFFIX=""
if [ "${LABELS:-unicode}" = "visual" ]; then
  CFG="configs/bn_rec_visual.yml"
  SUFFIX="_visual"
fi
[ -f "$CFG" ] || { echo "missing $CFG: run python training/make_bn_rec_config.py first" >&2; exit 1; }

case "$STAGE" in
  smoke)
    # Stage 0: memorize 200 lines; must reach acc >= 95% before anything else
    python "$PADDLE/tools/train.py" -c "$CFG" -o \
      "Train.dataset.label_file_list=[./data/ocr/synth/smoke$SUFFIX.txt]" \
      "Eval.dataset.label_file_list=[./data/ocr/synth/smoke$SUFFIX.txt]" \
      Global.epoch_num=150 "Global.eval_batch_step=[0,100]" \
      Global.save_model_dir=./output/bn_rec_smoke$SUFFIX \
      Optimizer.lr.learning_rate=0.001 Optimizer.lr.warmup_epoch=0 \
      Train.sampler.first_bs=32 "$@"
    ;;
  pilot)
    # Stage 1: 50k lines, 10 epochs (~3,900 steps at batch 128). Run once with Unicode-order labels
    # and once with visual order. Evaluate every 400 steps (the config's 2,000 would give only one
    # evaluation, so best_accuracy would be a mid-run model).
    python "$PADDLE/tools/train.py" -c "$CFG" -o \
      "Train.dataset.label_file_list=[./data/ocr/synth/synth_pilot$SUFFIX.txt]" \
      "Eval.dataset.label_file_list=[./data/ocr/synth/synth_val$SUFFIX.txt]" \
      Global.epoch_num=10 "Global.eval_batch_step=[0,400]" \
      Global.save_model_dir=./output/bn_rec_pilot$SUFFIX "$@"
    ;;
  main)
    # Stage 2: 400k synthetic + 50k YOLO crops, ~30 epochs.
    # Label files follow LABELS: with LABELS=visual every file must have a *_visual.txt twin
    # (real labels: make them with nid.bangla_text.to_visual_order, then run check_labels).
    python "$PADDLE/tools/train.py" -c "$CFG" -o \
      "Train.dataset.label_file_list=[./data/ocr/synth/synth_train$SUFFIX.txt,./data/ocr/yolo_crops/yolo_train$SUFFIX.txt]" \
      "Eval.dataset.label_file_list=[./data/ocr/real/real_val$SUFFIX.txt]" \
      Global.save_model_dir=./output/bn_rec$SUFFIX "$@"
    ;;
  finetune)
    # Stage 3: 70% synthetic + 30% real per epoch, LR 1e-4. Set R_SYNTH from the formula in the plan
    R_SYNTH="${R_SYNTH:?set R_SYNTH, e.g. 0.021}"
    python "$PADDLE/tools/train.py" -c "$CFG" -o \
      Global.pretrained_model=./output/bn_rec$SUFFIX/best_accuracy \
      Global.save_model_dir=./output/bn_rec_ft$SUFFIX Global.epoch_num=20 \
      Optimizer.lr.learning_rate=0.0001 Optimizer.lr.warmup_epoch=1 \
      "Train.dataset.label_file_list=[./data/ocr/synth/synth_train$SUFFIX.txt,./data/ocr/yolo_crops/yolo_train$SUFFIX.txt,./data/ocr/real/real_train$SUFFIX.txt]" \
      "Train.dataset.ratio_list=[$R_SYNTH,$R_SYNTH,1.0]" \
      "Eval.dataset.label_file_list=[./data/ocr/real/real_val$SUFFIX.txt]" "$@"
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 1
    ;;
esac
