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
| albumentations (original package) | Pinned in env-paddle; **not imported by our code** (`data_gen/degrade.py` uses OpenCV + numpy) | MIT | Can be removed from env-paddle. If ever used: **not `albumentationsx` (AGPL)** |
| FastAPI / uvicorn | API service | MIT / BSD | |
| rapidfuzz | Fuzzy matching | MIT | |
| FriBiDi 1.0.18 (conda-forge build, `fribidi-0.dll`) | Turns on Pillow's Bangla text shaping on Windows, for synthetic data only | LGPL-2.1-or-later | Loaded as a separate DLL by `scripts/setup_fribidi.py` + `data_gen/text_render.py`. Not committed, not shipped in production |
| Fonts: Kalpurush, Hind Siliguri, Noto Sans Bengali, Noto Serif Bengali, Arimo (pinned in `scripts/download_fonts.py`) | Drawing synthetic training images | OFL-1.1 | Not committed, not shipped. Details in `data_gen/fonts/README.md` |
| Font: Mukti (pinned by sha256) | Drawing synthetic training images | GPL-3.0-or-later WITH font exception | Not committed, not shipped |
| Fonts NOT cleared yet: Nikosh (maybe CC BY-NC-ND), SolaimanLipi (GPL), Siyam Rupali (unclear), SutonnyMJ (commercial), OCR-B (unclear), Nirmala UI (Windows EULA) | Candidates for synthetic images | **Legal to confirm** | Not used for training until confirmed. See `data_gen/fonts/README.md` |
| bijoy-unicode 1.0.1 (KovaPDF) | Unicode -> Bijoy so text can be drawn in SutonnyMJ (`data_gen/unicode_to_bijoy.py`) | MIT | `.venv-paddle` only, synthetic data only, not shipped. Code read before install |
| pyarrow 27.0.0 | Reads the Bangla Wikipedia parquet files (corpus builder only) | Apache-2.0 | `.venv-paddle` only, not shipped |
| nuhil/bangladesh-geocode @708b2db (BBS via UN OCHA HDX; GeoNames post codes) | Places and post codes for synthetic text; later `nid/resources/places_bbs.csv` | MIT; underlying data CC BY-IGO and CC BY 4.0 (attribution) | Details in `data/corpora/SOURCES.md`. **Ships** at runtime later (Step 11), so the attribution must ship too |
| faruk/bengali-names-vs-gender @ca5782a | Bangla names for synthetic text | AFL-3.0 | Synthetic data only, not shipped |
| Bangla Wikipedia (wikimedia/wikipedia 20231101.bn @b04c8d1) | General Bangla text lines for synthetic data | CC BY-SA 3.0 / GFDL | `data/corpora/general_bn.txt` (60k lines) is published in this public repo under CC BY-SA 3.0, credit in `data/corpora/SOURCES.md`; that file must keep CC BY-SA. Not shipped in the product |
| Pillow 13.0.0 | Drawing synthetic images | MIT-CMU (HPND) | Training data only (`.venv-paddle`); verify at the pinned version |
| numpy 2.3.5 | Everywhere, including production | BSD-3-Clause | **Ships** |
| PyYAML | Config files, including production | MIT | **Ships** |
| PyTorch 2.16.0 / torchvision 0.29.2 | YOLO training (`.venv-yolo`) | BSD-3-Clause | Training only, not shipped |
| onnx / onnxslim | YOLO export (`.venv-yolo`) | Apache-2.0 / MIT | Export only, not shipped; verify onnxslim at the pinned version |
| requests 2.34.2 | Downloads in the corpus builder | Apache-2.0 | Not shipped |
| zstandard 0.26.0 | Unpacking FriBiDi (`scripts/setup_fribidi.py`, Windows) | BSD-3-Clause | Not shipped |
| python-multipart | File uploads in FastAPI | Apache-2.0 | **Ships** |
| scikit-image, lmdb (py-lmdb), shapely, pyclipper | Imported by the PaddleOCR training code | BSD-3-Clause, OpenLDAP-2.8, BSD-3-Clause, MIT | Training only, not shipped; verify at the pinned versions |
| bnunicodenormalizer (if used) | Bangla normalization | TBD | Verify before use |
