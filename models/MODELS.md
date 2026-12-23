# Models

Model files are **not** committed. Keep them in this folder locally and back them up. Production must never download models at runtime.

## Starting (pretrained) models (Execution Plan Step 3)

| Purpose | Model | File (under `models/pretrained/`) | Size | sha256 | Source | Downloaded |
|---|---|---|---|---|---|---|
| Card + corners | `yolov8s-pose` | `yolov8s-pose/yolov8s-pose.pt` | 23,513,657 B | `234314cd8baf62616791aceb9ea6ad5c19f26cf6c0d8f3a1bfce1e23b186cfb3` | github.com/ultralytics/assets release v8.3.0 | laptop prep (before GPU move) |
| Fields | `yolov8s` | `yolov8s/yolov8s.pt` | 22,588,772 B | `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a` | github.com/ultralytics/assets release v8.3.0 | laptop prep (before GPU move) |
| English text | `en_PP-OCRv5_mobile_rec` (official ONNX) | `en_PP-OCRv5_mobile_rec_onnx/en_PP-OCRv5_mobile_rec_onnx_infer/inference.onnx` | 7,848,423 B | `b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f` | PaddleX official_inference_model/paddle3.0.0 | laptop prep (before GPU move) |
| Address line split | `PP-OCRv5_mobile_det` (official ONNX) | `PP-OCRv5_mobile_det_onnx/PP-OCRv5_mobile_det_onnx_infer/inference.onnx` | 4,826,518 B | `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d` | PaddleX official_inference_model/paddle3.0.0 | laptop prep (before GPU move) |
| Bangla rec start | `devanagari_PP-OCRv5_mobile_rec` **training weights** | `devanagari_PP-OCRv5_mobile_rec/devanagari_PP-OCRv5_mobile_rec_pretrained.pdparams` | 70,539,866 B | `5bd72af493e097f835ab13c70ae5168f75ff0504a432cc4313dfec5f22a57a83` | PaddleX official_pretrained_model | laptop prep (before GPU move) |
| Bangla rec fallback | `PP-OCRv5_mobile_rec` training weights (`--fallback`) | not downloaded | | pin in `scripts/download_pretrained.py` when first downloaded | PaddleX official_pretrained_model | |

The same hashes are pinned in `scripts/download_pretrained.py` (`PINNED_SHA256`); re-running it checks a copy.
`python training/export_onnx.py en_rec` / `text_det` copy the two official ONNX files to `models/en_rec.onnx`
and `models/text_det.onnx` (same sha256 as above) and write `models/en_dict.txt`.

## Our trained models

| Model | File | Trained from | Test report | Date |
|---|---|---|---|---|
| Card pose v1 | `card_pose_v1.onnx` | | | |
| Fields v1 | `fields_v1.onnx` | | | |
| Bangla rec v1 | `bn_rec_v1.onnx` + `bn_rec_v1/ben_dict.txt` | | | |

Each new version must beat the previous one on the frozen test set before release.
