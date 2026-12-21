# Models

Model files are **not** committed. Keep them in this folder locally and back them up. Production must never download models at runtime.

## Starting (pretrained) models (Execution Plan Step 3)

| Purpose | Model | Version | Source link | File location | Downloaded on |
|---|---|---|---|---|---|
| Card + corners | `yolov8s-pose.pt` | | Ultralytics | `models/pretrained/` | |
| Fields | `yolov8s.pt` | | Ultralytics | `models/pretrained/` | |
| English text | PaddleOCR English recognizer loaded by `PaddleOCR(lang="en")` (check exact name in the log) | paddleocr 3.8.0 | PaddleOCR model list | `models/pretrained/` | |
| Address line split | PP-OCRv5 mobile text detection | | PaddleOCR model list | `models/pretrained/` | |
| Bangla rec start | `devanagari_PP-OCRv5_mobile_rec` **training weights (.pdparams)**; fallback `PP-OCRv5_mobile_rec` | | PaddleOCR model list | `models/pretrained/devanagari_PP-OCRv5_mobile_rec/` | |

## Our trained models

| Model | File | Trained from | Test report | Date |
|---|---|---|---|---|
| Card pose v1 | `card_pose_v1.onnx` | | | |
| Fields v1 | `fields_v1.onnx` | | | |
| Bangla rec v1 | `bn_rec_v1.onnx` + `bn_rec_v1/ben_dict.txt` | | | |

Each new version must beat the previous one on the frozen test set before release.
