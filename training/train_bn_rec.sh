#!/usr/bin/env bash
# Bangla recognizer training stages (Bangla_OCR_Training_Plan.md Steps 12-16).
# Run in env-paddle from the repo root, after:
#   1. scripts/setup_paddleocr.sh
#   2. python training/make_bn_rec_config.py
#   3. python data_gen/build_dict.py ... and python data_gen/check_labels.py ... (must pass)
#
# Usage: training/train_bn_rec.sh smoke|pilot|main|finetune [extra -o overrides]

set -euo pipefail

STAGE="${1:?usage: train_bn_rec.sh smoke|pilot|main|finetune}"
shift || true

PADDLE="third_party/PaddleOCR"
CFG="configs/bn_rec.yml"

case "$STAGE" in
  smoke)
    # Stage 0: memorize 200 lines; must reach acc >= 95% before anything else
    python "$PADDLE/tools/train.py" -c "$CFG" -o \
      "Train.dataset.label_file_list=[./data/ocr/synth/smoke.txt]" \
      "Eval.dataset.label_file_list=[./data/ocr/synth/smoke.txt]" \
      Global.epoch_num=150 "Global.eval_batch_step=[0,100]" \
      Global.save_model_dir=./output/bn_rec_smoke \
      Optimizer.lr.learning_rate=0.001 Optimizer.lr.warmup_epoch=0 \
      Train.sampler.first_bs=32 "$@"
    ;;
  pilot)
    # Stage 1: 50k lines, 10 epochs. Run once with Unicode-order labels and once with visual order
    python "$PADDLE/tools/train.py" -c "$CFG" -o \
      "Train.dataset.label_file_list=[./data/ocr/synth/synth_pilot.txt]" \
      Global.epoch_num=10 Global.save_model_dir=./output/bn_rec_pilot "$@"
    ;;
  main)
    # Stage 2: 400k synthetic + 50k YOLO crops, ~30 epochs
    python "$PADDLE/tools/train.py" -c "$CFG" "$@"
    ;;
  finetune)
    # Stage 3: 70% synthetic + 30% real per epoch, LR 1e-4. Set R_SYNTH from the formula in the plan
    R_SYNTH="${R_SYNTH:?set R_SYNTH, e.g. 0.021}"
    python "$PADDLE/tools/train.py" -c "$CFG" -o \
      Global.pretrained_model=./output/bn_rec/best_accuracy \
      Global.save_model_dir=./output/bn_rec_ft Global.epoch_num=20 \
      Optimizer.lr.learning_rate=0.0001 Optimizer.lr.warmup_epoch=1 \
      "Train.dataset.label_file_list=[./data/ocr/synth/synth_train.txt,./data/ocr/yolo_crops/yolo_train.txt,./data/ocr/real/real_train.txt]" \
      "Train.dataset.ratio_list=[$R_SYNTH,$R_SYNTH,1.0]" "$@"
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 1
    ;;
esac
