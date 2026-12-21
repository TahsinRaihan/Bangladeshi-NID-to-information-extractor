# Bangla NID Extractor

A self-hosted pipeline that reads Bangladeshi National ID cards (Smart NID and Old Laminated NID) from phone photos and returns clean JSON with a confidence score for every field.

The full step-by-step plan is in [NID_Execution_Plan.md](NID_Execution_Plan.md).

## How It Works

1. **Quality check (OpenCV).** Rejects photos that are too small, blurry, dark, or full of glare, with a clear reason code.
2. **Find the card (YOLOv8-pose).** Finds the card, its type and side (smart/old, front/back), and its 4 corners.
3. **Flatten the card (OpenCV).** Perspective transform to a straight 1600 × 1009 px card. Upside-down photos are fixed too.
4. **Find the fields (YOLOv8).** One box per field. The portrait and signature are detected only so they can be skipped.
   - Front: `name_bn`, `name_en`, `father_bn`, `mother_bn`, `spouse_bn` (if present), `dob`, `nid_no`
   - Back: `address_bn`, `blood_group`, `birth_place`, `issue_date`, `barcode`
5. **Read the fields (PaddleOCR).**
   - English fields → PaddleOCR's pretrained English recognizer
   - Bangla fields → a PaddleOCR recognizer we train on Bangla
   - Address → split into lines, then read line by line
   - Barcode (PDF417) → `zxing-cpp`, used only as a cross-check
6. **Clean and validate (Python).** Bangla → English digits, 10/13/17-digit NID checks, date checks, address parsing against official place names, barcode-vs-OCR comparison.
7. **JSON output.** Low-confidence fields are flagged for the user to confirm in the app.

Image enhancement (CLAHE, upscaling, filtering) is off by default. It is only turned on if an A/B test on real photos shows it helps.

All models run as ONNX on CPU in production. No cloud OCR or LLM APIs are used.

## Project Structure

```text
bangla-nid-extractor/
├── NID_Execution_Plan.md         # whole pipeline, step by step
├── Bangla_OCR_Training_Plan.md   # Bangla recognizer, step by step
├── LICENSES.md                   # license of every model and library
├── configs/          # YOLOv8 dataset configs, PaddleOCR Bangla overrides, pipeline.yaml (runtime)
├── data_gen/         # corpora, templates, fonts, synthetic data, real-data splits and label conversion, label checks
├── nid/              # the pipeline (python -m nid):
│                     #   quality -> card_detector + geometry (OpenCV straightening) -> field_detector
│                     #   -> enhance (off by default) -> ocr (English + Bangla) + barcode
│                     #   -> postprocess -> confidence -> pipeline (JSON)
├── training/         # YOLOv8 + PaddleOCR training, ONNX export
├── eval/             # evaluation tools and reports
├── api/              # FastAPI service
├── scripts/          # one-time setup: PaddleOCR source checkout, pretrained model download
├── experiments/      # quick tests (OCR baseline, barcode check)
├── docs/             # card field list
├── tests/            # unit tests (skipped until each module is written)
├── requirements/     # env-yolo, env-paddle, env-serve, dev
├── data/             # local only, folder skeleton in git (see data/README.md)
├── models/           # local only, see models/MODELS.md
└── Dockerfile
```

`data/` and `models/` hold only READMEs and empty-folder markers in git. **Never commit real NID images.**

## License Note

YOLOv8 (Ultralytics) is AGPL-3.0. A license decision (Ultralytics Enterprise license or AGPL compliance) is required before production use. See Step 30 of the plan.
