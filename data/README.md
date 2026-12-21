# data/

**Nothing in this folder is committed except this README and the empty-folder `.gitkeep` files.** Real NID data stays on the secure, encrypted, access-controlled server. Never put it in git, chat or email.

| Folder | Contents |
|---|---|
| `samples/` | The few demo/test photos used in `experiments/` |
| `real/raw/` | Consented real card photos |
| `real/labels/` | Card class + corners, field boxes, typed text (CVAT / Label Studio exports) |
| `real/splits/` | `train.txt`, `val.txt`, `test.txt`: card IDs. **Split by card, not by photo.** `test.txt` is frozen; record its checksum |
| `synthetic/cards/` | Generated full cards + the true text per field |
| `synthetic/yolo_card/` | YOLOv8-pose dataset (scenes + 4 corners) |
| `synthetic/yolo_fields/` | YOLOv8 dataset (flat cards + field boxes) |
| `ocr/synth/` | Synthetic Bangla line images + `synth_pilot.txt`, `synth_train.txt`, `synth_val.txt`, `smoke.txt` |
| `ocr/yolo_crops/` | Crops cut by the YOLO field model + `yolo_train.txt` |
| `ocr/real/` | Real Bangla line crops + `real_train.txt`, `real_val.txt`, `real_test.txt` |
| `ocr/hard/` | Targeted lines for top mistakes (Stage 4) + `hard_train.txt` |
| `corpora/` | Name, place and text lists + `SOURCES.md` (source and license of each) |

Label files: `path<TAB>text`, UTF-8 without BOM, LF line endings.
