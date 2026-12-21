# Experiment 01: Off-the-shelf OCR baseline

First quick test of existing OCR tools (EasyOCR `bn+en`, PaddleOCR `en`, RapidOCR, Tesseract `ben+eng`) on two sample cards.

- The sample photos are real NIDs, so they are **not in git**. They live in `data/samples/` locally.
- The benchmark report contains personal data read from the card, so it is saved to `data/samples/ocr_benchmark_report.txt` (also not in git).
- Run from this folder: `python benchmark_all_ocrs.py`.

**Findings:**
- On the old-card front, English text was read well by every engine. Only EasyOCR read Bangla lines, partly.
- On the back photo, all engines failed because the photo is too blurry. This shows the quality gate matters.
- PaddleOCR was tested with `lang="en"` only, so this is **not** a Bangla test.

The proper baseline (Execution Plan Step 7) runs on the real val set with `eval/evaluate.py`.
