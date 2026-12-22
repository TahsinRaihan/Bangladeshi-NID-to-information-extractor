# Third-Party License Tracker

Every library, model weight, font and data source we use must be listed here **before** it ships. Legal must confirm each row at the exact version we use.

| Item | Used for | License | Status / notes |
|---|---|---|---|
| Ultralytics YOLOv8 (code + trained models) | Card and field detection | **AGPL-3.0** | **Decision needed before production:** buy an Ultralytics Enterprise license, or accept AGPL for the service source. Fine for prototyping and training |
| PaddleOCR (code + pretrained weights) | Bangla and English text recognition, text line detection | Apache-2.0 | Verify for the pinned version and each weight file |
| PaddlePaddle | Training the Bangla recognizer | Apache-2.0 | |
| paddle2onnx | Export to ONNX | Apache-2.0 | |
| onnxruntime | Production inference | MIT | |
| OpenCV | Image processing, homography | Apache-2.0 | |
| zxing-cpp | PDF417 barcode reading | Apache-2.0 | |
| albumentations (original package) | Synthetic data damage | MIT | **Do not use `albumentationsx` (AGPL)** |
| FastAPI / uvicorn | API service | MIT / BSD | |
| rapidfuzz | Fuzzy matching | MIT | |
| FriBiDi 1.0.18 (conda-forge build, `fribidi-0.dll`) | Turns on Pillow's Bangla text shaping on Windows, for synthetic data only | LGPL-2.1-or-later | Loaded as a separate DLL by `scripts/setup_fribidi.py` + `data_gen/text_render.py`. Not committed, not shipped in production |
| Fonts (Nikosh, SolaimanLipi, SutonnyMJ, Kalpurush, Siyam Rupali, Noto Bengali, Hind Siliguri, Mukti) | Synthetic data | TBD per font | Fill in from `data_gen/fonts/README.md` |
| Name / place / text corpora | Synthetic data | TBD per source | Fill in from `data/corpora/SOURCES.md` |
| bnunicodenormalizer (if used) | Bangla normalization | TBD | Verify before use |
