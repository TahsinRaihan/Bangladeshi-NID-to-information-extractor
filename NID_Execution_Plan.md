# Bangla NID Extractor: Step-by-Step Execution Plan

This is the single source of truth for the project.

---

## 0. What We Are Building

**Input:** Two phone photos of one Bangladeshi NID card: the front and the back.

**Output:** One JSON object. Every printed field has a value, a confidence score, and a "needs review" flag.

**Card types we support:**

| | Smart NID | Old Laminated NID |
|---|---|---|
| NID number | 10 digits | 13 or 17 digits |
| Barcode on back | Yes (PDF417) | Yes (PDF417, seen on our sample). Contents must be checked |
| Main problems | Glare, scratches | Lamination glare, fading, yellowing, many print variants |

**The pipeline in one picture:**

```
 front.jpg + back.jpg
        |
        v
 [1] Quality check         OpenCV: size, blur, brightness
        |
        v
 [2] Find the card          YOLOv8-pose: card type + side + 4 corners
        |
        v
 [3] Flatten the card       OpenCV homography -> straight card, fixed size
        |
        v
 [4] Find the fields        YOLOv8 detector: one box per field
        |
        v
 [5] Read the fields        PaddleOCR:
        |                     - English fields -> pretrained English recognizer
        |                     - Bangla fields  -> our Bangla recognizer (we train it)
        |                     - Address        -> split into lines, then Bangla recognizer
        |                   zxing-cpp: read the barcode (cross-check only)
        v
 [6] Clean and check        Python rules: digits, NID format, dates, address, barcode match
        |
        v
 [7] JSON + confidence      Low-confidence fields -> user review screen in the app
```

**Things we decided (do not re-open without a reason):**

1. Detection: **YOLOv8** (Ultralytics) + **OpenCV**.
2. English text: **PaddleOCR's pretrained English recognizer**, used as is unless it misses its targets.
3. Bangla text: **PaddleOCR recognizer trained by us on Bangla**.
4. Barcode: **zxing-cpp**, read on the **server**. It is a cross-check, never the only source of truth.
5. Image enhancement (CLAHE, upscaling, filtering) is **off by default**. We only turn it on if a test proves it helps (Step 24).
6. No cloud OCR/LLM APIs. All images stay on our servers.
7. Out of scope: face matching, liveness, checking against Election Commission data.

**Things we assume (confirm with Legal/Compliance in Step 4):**

- Consented real NID images may be used for **training**, not only testing. If Legal says "testing only", skip the "real data" parts of Steps 14–16. Expect lower accuracy and a higher review rate.

---

## Part A: Setup

### Step 1. Clean up the repo

1. Move the sample NID images out of git. Remove them from git history too (`git filter-repo`), then force-push.
2. Add to `.gitignore`:
   ```
   data/
   models/
   runs/
   *.jpg
   *.jpeg
   *.png
   *.onnx
   *.pt
   *.pdparams
   ```
3. Create this folder structure:

```text
bangla-nid-extractor/
├── README.md
├── NID_Execution_Plan.md          <- this file
├── requirements/                   <- one file per environment (Step 2)
├── configs/
│   ├── card_pose.yaml              <- YOLOv8 dataset config, card model
│   ├── fields.yaml                 <- YOLOv8 dataset config, field model
│   └── bn_rec.yml                  <- PaddleOCR Bangla recognizer config
├── data_gen/
│   ├── corpora/                    <- scripts that build name/address/text lists
│   ├── templates/                  <- blank card templates + field positions (JSON)
│   ├── fonts/                      <- font files (gitignored if license forbids sharing)
│   ├── generate_cards.py           <- synthetic card images + YOLO labels
│   ├── generate_ocr_strips.py      <- synthetic text-line images + text labels
│   └── degrade.py                  <- blur, glare, noise, perspective, etc.
├── nid/                            <- the actual pipeline (a Python package)
│   ├── quality.py                  <- Step 19
│   ├── card_detector.py            <- YOLOv8-pose + homography
│   ├── field_detector.py           <- YOLOv8 fields
│   ├── ocr.py                      <- English + Bangla recognizers, address line split
│   ├── bangla_text.py              <- normalization, visual-order transform, digits
│   ├── barcode.py                  <- zxing-cpp
│   ├── postprocess.py              <- validators, address parser
│   ├── confidence.py               <- confidence + review decision
│   └── pipeline.py                 <- runs everything end to end
├── training/
│   ├── train_card_model.py
│   ├── train_field_model.py
│   ├── train_bn_rec.sh
│   └── export_onnx.py
├── eval/
│   ├── evaluate.py                 <- per-field accuracy, CER, review rate, latency
│   └── reports/
├── api/
│   └── main.py                     <- FastAPI service
├── tests/
├── Dockerfile
└── data/  models/                  <- local only, never committed
```

**Done when:** the repo has no NID images in it or its history, and the folders exist.

### Step 2. Set up three Python environments

Training libraries clash, so keep them apart. Use **Linux or WSL2** for training. Paddle GPU and Bangla text rendering are much less painful there than on plain Windows.

| Environment | Used for | Main packages |
|---|---|---|
| `env-yolo` | Train and export YOLOv8 | `ultralytics` (8.3.x), `torch` with CUDA, `opencv-python` |
| `env-paddle` | Train and export the Bangla recognizer, data generation | `paddlepaddle-gpu` (3.x), `paddleocr` (3.x) source checkout, `paddle2onnx`, `Pillow` with raqm, `albumentations` (original MIT package) |
| `env-serve` | Production service | `onnxruntime`, `opencv-python-headless`, `zxing-cpp`, `numpy`, `fastapi`, `uvicorn`, `rapidfuzz` |

Rules:
- Pin **exact versions** in `requirements/*.txt` after the first working install.
- Install `albumentations`, **not** `albumentationsx`. The new package is AGPL.
- Production runs **only ONNX models** in `onnxruntime`. Ultralytics and Paddle are not installed in production. The service is then smaller, faster to start, and easier to secure.

**Hardware:**
- Training: 1 GPU with 24 GB (RTX 4090 / A10 / L4 class), 64 GB RAM, 1 TB SSD.
- Production: CPU only, 8–16 vCPU, 16–32 GB RAM per node.

**Done when:** each environment installs from its requirements file on a clean machine.

### Step 3. Pin the pretrained models we start from

Download these once, record the exact name and version in `models/MODELS.md`, and keep copies in `models/` (gitignored, backed up). Production must never download models at runtime.

| Purpose | Starting model | Notes |
|---|---|---|
| Card + corners | `yolov8s-pose.pt` | Ultralytics |
| Fields | `yolov8s.pt` | Ultralytics |
| English text | The recognizer `PaddleOCR(lang="en")` loads (PP-OCRv5 English mobile recognizer in PaddleOCR 3.x) | Check the exact name in the PaddleOCR log |
| Text lines inside the address box | PaddleOCR PP-OCRv5 mobile **text detection** model | Language-independent, used as is |
| Bangla text (starting weights) | PP-OCRv5 mobile **recognition** model | We keep the backbone and replace the output layer with our Bangla character list. If PaddleOCR by then ships an official Bengali recognizer, start from that instead |

**Done when:** all files are in `models/` and `MODELS.md` lists names, versions, and download sources.

---

## Part B: Real Data

### Step 4. Get approvals and collect real cards

1. Legal/Compliance signs the consent form. It must cover: training use, storage place, who can access, and deletion date.
2. Collect cards from employees and pilot users.

**How many:**

| | Minimum | Target |
|---|---|---|
| Cards (front + back each) | 300 | 600 |
| Smart NID share | at least 40% | |
| Old NID share | at least 40% (include both 13- and 17-digit) | |
| Phone models | 10 | 15+ |
| Each card photographed | 2 times (different light/angle/background) | 3 times |

Capture mix: indoor and outdoor light, flash and no flash, tilted up to about 30°, different backgrounds (table, hand, fabric), new and worn cards.

3. Store everything on one encrypted, access-controlled server. Never put it in git, chat, or email.

**Split by card, not by photo.** All photos of one card go into the same split, or the test results will lie.

| Split | Share | Used for |
|---|---|---|
| **Test** (frozen) | 35% of cards (min 100 cards) | Final numbers only. Nobody trains or tunes on it |
| **Val** | 15% | Choosing thresholds, comparing experiments |
| **Train** | 50% | Mixed into model training |

**Done when:** the split lists (`data/real/splits/*.txt`) exist and the test list is frozen. Record its checksum.

### Step 5. Finalize the field list and check the barcodes

1. Look at all collected cards and write down the **exact fields** on each card type and side.
2. Run zxing-cpp on every back image, using the **original full-resolution photo**. Write down:
   - Does it decode? What percent of the time?
   - Which fields does it contain (NID number, English name, date of birth, others)?
   - Is it plain text, or binary/encrypted?

   **Old cards also have a PDF417 barcode**, so check both types.
3. Write the result into `docs/card_fields.md`. Every later step uses this list.

**Starting field classes** (one shared list for all card types; edit after this step):

| ID | Class | Side | Read with |
|---|---|---|---|
| 0 | `name_bn` | front | Bangla |
| 1 | `name_en` | front | English |
| 2 | `father_bn` | front | Bangla |
| 3 | `mother_bn` | front | Bangla |
| 4 | `spouse_bn` | front (only if present) | Bangla |
| 5 | `dob` | front | English |
| 6 | `nid_no` | front | English (digits only) |
| 7 | `portrait` | front | **ignored**, detected only so we skip it |
| 8 | `signature` | front | **ignored** |
| 9 | `address_bn` | back | Bangla, line by line |
| 10 | `blood_group` | back | English |
| 11 | `birth_place` | back | Bangla |
| 12 | `issue_date` | back | Bangla (Bangla digits) |
| 13 | `barcode` | back | zxing-cpp |

Boxes cover **only the value**, not the printed label. For example, the box covers "Mst Fatema Begum", not "Name:".

**Done when:** `docs/card_fields.md` is agreed and the barcode contents are known.

### Step 6. Label the real data

Use **CVAT** or **Label Studio**, self-hosted on the same secure server.

Three labeling jobs:

| Job | What to draw/type | For |
|---|---|---|
| A. Card | One box around the card + class (`smart_front`, `smart_back`, `old_front`, `old_back`) + 4 corner points **in the card's own order**: top-left, top-right, bottom-right, bottom-left *as the card reads*, even if the photo is upside down | Card model (Step 14) |
| B. Fields | Boxes from the table in Step 5, drawn on the **flattened** card image (flatten using the 4 corners from job A) | Field model (Step 15) |
| C. Text | Type the exact text of every field box. For the address, one line of text per printed line | Recognizer training + all evaluation |

Labeling rules for text (job C):
- Type exactly what is printed, including prefixes like মোঃ, মোছাঃ, মৃত.
- Bangla digits stay Bangla (১২০৭). English digits stay English.
- Run every label through the normalizer from Step 8 before saving.
- A second person checks 100% of `nid_no` and `dob` labels and 20% of the rest.

Tip: once the first models exist, pre-fill labels with them and let people **correct** instead of typing from scratch. This is 3–5× faster.

**Done when:** train and val are fully labeled, test is fully labeled and double-checked.

---

## Part C: Measure Before We Build

### Step 7. Build the evaluation tool first

`eval/evaluate.py` takes predicted JSON + true labels and reports:

| Metric | Meaning |
|---|---|
| **Exact match %** per field | Whole field exactly right |
| **CER** per field | Character error rate (for Bangla text) |
| **Review rate** | % of cards where at least one field is flagged for user review |
| **False-confidence rate** | % of fields that are **wrong but not flagged**. This is the most important number |
| **Card detection rate** | % of photos where the card and side are found correctly |
| **Latency** | p50 and p95 seconds per card (front + back) |

Results are broken down by card type, side, and phone model.

Then run today's off-the-shelf tools (EasyOCR `bn+en`, PaddleOCR `en`, Tesseract `ben+eng`) on the **val** set and save the result as `eval/reports/baseline.md`. Every later step must beat this.

**Launch targets** (on the frozen test set):

| Field | Target |
|---|---|
| `nid_no` | ≥ 99.5% exact on non-flagged cards; false-confidence ≤ 0.2% |
| `dob` | ≥ 99% exact on non-flagged cards; false-confidence ≤ 0.5% |
| `name_en` | ≥ 97% exact |
| `name_bn`, `father_bn`, `mother_bn` | ≥ 90% exact, CER ≤ 2% |
| `address_bn` | CER ≤ 5% |
| `blood_group`, `issue_date`, `birth_place` | ≥ 95% exact |
| Card found + correct side | ≥ 99% |
| Review rate | ≤ 25% at launch, lower over time |
| Latency (CPU, both sides) | p95 ≤ 1.5 s |

**Done when:** `evaluate.py` runs on the val set and `baseline.md` exists.

---

## Part D: Bangla Text Foundation

These steps decide how good the Bangla recognizer can get. Do not rush them.

### Step 8. Write `nid/bangla_text.py`

It has four functions. Each one needs unit tests in `tests/`.

**8a. `normalize(text)`.** Run on **every** label (synthetic and real) and on every model output.
- Unicode NFC normalization.
- Merge the variant forms of য়, ড়, ঢ় into one fixed form (pick one and always use it).
- Handle ৎ vs ত্ + ZWJ the same way every time.
- Remove zero-width characters (ZWJ, ZWNJ) unless a test shows they matter.
- Collapse repeated spaces.
- Check `bnunicodenormalizer` (Bengali.AI) as a base. Verify its license first.

**8b. `to_visual_order(text)` and `from_visual_order(text)`.** These fix the "vowel sign order" problem.
- The problem: ি, ে, ৈ are **drawn to the left** of their consonant but **stored after it** in Unicode. ো and ৌ are drawn on both sides. The PaddleOCR recognizer reads left to right (CTC), so it struggles with this.
- `to_visual_order`:
  1. Split ো → ে + া and ৌ → ে + ৗ.
  2. Move ি, ে, ৈ to **before** the consonant cluster they belong to. A cluster is a consonant, plus any `্ + consonant` chain, plus an optional nukta. For example, in ক্ষি the ি moves before ক্ষ.
- `from_visual_order` does the exact reverse and merges ে+া back to ো and ে+ৗ back to ৌ.
- **Test:** for every line in the full text corpus (Step 9), `from_visual_order(to_visual_order(x)) == x`. It must pass 100%.

**8c. `bn_to_ascii_digits(text)`.** Map ০১২৩৪৫৬৭৮৯ → 0123456789.

**8d. `build_dictionary(corpus)`.** Writes `ben_dict.txt`: one character per line, every character that appears in the normalized corpus:
- all Bangla letters, vowel signs, hasant (্), nukta, ং ঃ ঁ, ৎ
- Bangla digits ০–৯ and English digits 0–9
- punctuation seen on cards: `: - / , . ( ) '`
- space (set `use_space_char: true` in the config)

Note: the dictionary holds **single Unicode characters**, not whole conjuncts. A conjunct like ক্ষ is read as the sequence ক + ্ + ষ.

**Done when:** all tests pass, including the 100% round-trip test.

### Step 9. Build the text corpora

All in `data/corpora/`. Write down the source and license of each in `data/corpora/SOURCES.md`.

| Corpus | Size | Where it comes from |
|---|---|---|
| Bangla first names (male/female) | 5,000+ | Public Bangladeshi name lists |
| Bangla family names / second parts | 1,000+ | Same |
| Name prefixes | all common | মোঃ, মোছাঃ, মোসাম্মৎ, মৃত, শেখ, সৈয়দ, etc. |
| English versions of names | matched to the Bangla lists where possible | Same lists, or simple transliteration |
| Places: division, district, upazila/thana, union, post office + post code | full official list | BBS geocode data |
| Village / road / house words | 5,000+ | Public geocode/village lists + made-up road names ("৩/১ শাহজাহান রোড") |
| General Bangla text (for rare conjunct coverage) | 50,000+ sentences | Bangla Wikipedia or similar open text |

Generators:
- **Fake NID numbers:** 10, 13, and 17 digits. A 17-digit number starts with a birth year that matches the fake DOB.
- **Fake dates:** DOB from 1930 to today minus 18 years. Issue dates from 2008 to today.
- **Blood groups:** A+, A−, B+, B−, AB+, AB−, O+, O−.
- **Addresses:** use the same label pattern as real cards: `বাসা/হোল্ডিং: …, গ্রাম/রাস্তা: …, ডাকঘর: … - ১২০৭, <upazila>, <district>`. Copy the exact pattern from real samples.

**Coverage rule:** after generation, count characters and conjuncts. Every Bangla character must appear at least 2,000 times. Every conjunct that appears in the corpus must appear at least 200 times. Add general-text lines until this is true.

**Done when:** corpora exist, `SOURCES.md` is filled, and the coverage check passes.

### Step 10. Fonts and rendering check

1. Collect Unicode Bangla fonts: **Kalpurush, SolaimanLipi, Nikosh, Siyam Rupali, Noto Sans Bengali, Noto Serif Bengali, Hind Siliguri, Mukti**. Check each license.
2. **SutonnyMJ is not a Unicode font.** It uses Bijoy encoding. If we use it, we must convert text Unicode → Bijoy before drawing. Older cards may use Bijoy-style fonts, so this may matter. Check visually against real samples.
3. For English: Arial-like sans fonts, plus OCR-B-like fonts for numbers if real cards use them.
4. Check that Pillow can shape Bangla:
   ```python
   from PIL import features
   assert features.check("raqm")   # must be True
   ```
   Then render a test page with ক্ষ, জ্ঞ, ন্ত, স্ট, ক্ষ্ম, র্কি, ো, ৌ in every font, and have a Bangla reader check it by eye. **If raqm is missing, conjuncts come out broken and the model learns garbage.** Use Linux/WSL2 for generation if Windows Pillow fails this check.
5. Pick, for each card type, the 2–3 fonts that look closest to the real card print.

**Done when:** the test page looks correct to a Bangla reader for every font we keep.

---

## Part E: Synthetic Data

### Step 11. Make blank card templates

For each card type and side (`smart_front`, `smart_back`, and each old-card print variant you found in Step 5):

1. Take the cleanest, sharpest consented photo or scan of that card.
2. Flatten it to the canonical size **1600 × 1009 px** (the card's real 85.6 × 54 mm ratio).
3. Erase all personal text, the portrait, signature and barcode by editing or inpainting. Keep the printed labels ("নাম:", "Name:", "পিতা:"…), logos, and background pattern.
4. Save `templates/<type>.png` and `templates/<type>.json`. The JSON holds, for each field: position, max width, font, size, color (for example, the old-card NID number is red), and alignment.

**Done when:** every card variant has a template, and an overlay of the template on a real card lines up.

### Step 12. Generate synthetic card images (for YOLOv8)

`data_gen/generate_cards.py` does this for each image:
1. Pick a template and fill every field with fake data from Step 9. Draw the text with a matching font and small random changes in size (±5%), letter spacing, and ink darkness.
2. Add a fake portrait (blurred random face-like shape or a synthetic face with a clear license), a fake scribble signature, and a **real, decodable** PDF417 barcode that encodes the fake data in the format found in Step 5.
3. Save the flat card + field boxes (YOLO format) → **field-model data**.
4. Paste the card onto a random background photo (desks, hands, cloth, papers). Apply perspective tilt (up to 35°), rotation (any angle, including upside down), and scale (card fills 30–90% of the image). Save the 4 corners and class → **card-model data**.
5. Apply `degrade.py` (OpenCV + albumentations): motion/defocus blur, noise, low light, shadows, **glare spots and lamination shine**, color shift, fading/yellowing (old cards), JPEG compression (quality 30–95), random downscale (simulating cheap cameras). Use a mix: about 30% light, 50% medium, 20% heavy.

**Counts:**

| Set | Images |
|---|---|
| Card-model scenes | 8,000 total (2,000 per class) |
| Field-model flat cards | 8,000 total (2,000 per class; split old-card share across variants) |
| Synthetic val (to catch bugs, not for final numbers) | 500 each |

**Done when:** a random sample of 50 images looks believable next to real photos, and boxes/corners are drawn correctly on them (visual check script).

### Step 13. Generate synthetic text-line images (for the Bangla recognizer)

`data_gen/generate_ocr_strips.py` makes single-line images, the same kind of crop the field model will give the recognizer.

For each line:
1. Pick text by type:

   | Text type | Share |
   |---|---|
   | Names (with prefixes) | 35% |
   | Address lines (cut the way real cards break lines) | 35% |
   | Short fields: birth place, Bangla dates (issue date) | 15% |
   | General text for conjunct coverage | 15% |

2. Draw it on a background cut from the card templates (real texture), with the Step 10 fonts.
3. Crop around the text with small random padding (2–10 px) and small random mistakes (cut 1–3 px into the text sometimes, slight rotation ±3°). The field model's boxes will not be perfect, so the recognizer must handle this.
4. Apply `degrade.py` effects (lighter than for full cards).
5. Save the image and its label. The label is normalized (Step 8a) and then converted with `to_visual_order` (Step 8b) if the pilot in Step 16 chooses that.

Label file format (PaddleOCR): one line per image, `relative/path.png<TAB>label text`.

**Counts:**

| Set | Lines |
|---|---|
| Pilot set (Step 16a) | 50,000 |
| Full training set | 500,000 (minimum 300,000) |
| Synthetic val | 10,000 |

**Done when:** the coverage check from Step 9 passes on the generated set, and 100 random lines look right to a Bangla reader.

---

## Part F: Train the Models

### Step 14. Train the card model (YOLOv8-pose)

**What it does:** finds the card in the photo, tells us its class (`smart_front`, `smart_back`, `old_front`, `old_back`), and gives its 4 corners in the card's own order. Because corners are labeled in card order, flattening also fixes upside-down photos.

**Data:** 8,000 synthetic scenes + all real **train** photos (repeat real photos ×5 in the list so they matter). Validate on real **val**.

**Dataset config (`configs/card_pose.yaml`):**
```yaml
path: data/yolo_card
train: images/train
val: images/val
kpt_shape: [4, 3]          # 4 corners, (x, y, visible)
flip_idx: [1, 0, 3, 2]     # only used if flipping is on; we keep flipping off
names: {0: smart_front, 1: smart_back, 2: old_front, 3: old_back}
```

**Training:**
```bash
yolo pose train model=yolov8s-pose.pt data=configs/card_pose.yaml \
  imgsz=640 epochs=150 batch=32 patience=30 \
  fliplr=0.0 flipud=0.0 degrees=180 perspective=0.0005 \
  mosaic=0.5 hsv_v=0.5
```
- `fliplr=0` and `flipud=0`: a mirrored card does not exist in real life, and mirroring breaks the class.
- `degrees=180`: teaches the model upside-down and sideways cards.

**Checks on real val:**
- Correct class ≥ 99%.
- Average corner error ≤ 1% of card width.
- After flattening, the text is upright in ≥ 99.5% of cases.

**Done when:** these checks pass. Save `models/card_pose_v1.pt`.

### Step 15. Train the field model (YOLOv8)

**What it does:** on the flattened 1600 × 1009 card, draws one box per field (classes from Step 5).

**Data:** 8,000 synthetic flat cards + real **train** cards flattened with their labeled corners (repeat ×5). Validate on real **val**.

**Training:**
```bash
yolo detect train model=yolov8s.pt data=configs/fields.yaml \
  imgsz=1024 epochs=120 batch=16 patience=30 \
  fliplr=0.0 flipud=0.0 mosaic=0.0 degrees=3 translate=0.05 scale=0.15 \
  hsv_v=0.5
```
- `mosaic=0`: the layout of the card is useful information, and mosaic mixes it up.
- `imgsz=1024`: text boxes are small, and a larger input keeps them sharp.
- Small `degrees`/`translate`/`scale`: corner errors from Step 14 make flattening a bit imperfect, so the field model must be tolerant.

**Checks on real val:**
- mAP@0.5 ≥ 0.98 for every text field.
- Recall ≥ 99.5% for `nid_no` and `dob`.
- Boxes do not cut off text (check by drawing 100 random results).

**Done when:** checks pass. Save `models/fields_v1.pt`.

### Step 16. Train the Bangla recognizer (PaddleOCR)

**16a. Pilot: choose the label format (about 1 day of GPU time).**
Train two small models on the 50,000-line pilot set for the same number of steps:
- **A:** labels in normal Unicode order.
- **B:** labels in visual order (`to_visual_order`), with `from_visual_order` applied to outputs before scoring.

Compare CER on **real val Bangla lines** (from Step 6, job C). Keep the winner for everything below. We expect B to win on words with ি, ে, ৈ, ো, ৌ. Check those words separately.

**16b. Full training on synthetic data.**

Config `configs/bn_rec.yml`: copy PaddleOCR's `configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml` (or the matching file in the PaddleOCR version you pinned) and change:

| Setting | Value | Why |
|---|---|---|
| `Global.character_dict_path` | `data_gen/ben_dict.txt` | Our Bangla characters |
| `Global.use_space_char` | `true` | Names and addresses have spaces |
| `Global.max_text_length` | `100` | Long address lines |
| `Global.pretrained_model` | PP-OCRv5 mobile rec weights | Reuse the backbone. The output layer does not match the new dictionary and is trained from scratch (Paddle skips mismatched layers and logs a warning; this is expected) |
| Image shape | `[3, 48, 640]` | Wide enough that long address lines are not squeezed |
| `Train.dataset.label_file_list` | synthetic train list | |
| `Eval.dataset.label_file_list` | real val Bangla lines | We judge on real data |
| `Optimizer.lr` | cosine, start 0.0005, warmup 2 epochs | |
| `epochs` | 60 | |
| Batch size | 128 (reduce if GPU memory runs out) | |

```bash
python tools/train.py -c configs/bn_rec.yml
```
Expected time: about 1–2 days on one 24 GB GPU for 500,000 lines.

**16c. Fine-tune with real data.**
Continue from the best 16b checkpoint for 15–20 epochs with a lower start LR (0.0001). Use this training mix:
- 70% synthetic lines
- 30% real **train** Bangla lines (about 2,000–5,000 lines, repeated to fill the 30%)

**Checks on real val:**
- Bangla name lines: CER ≤ 2%, exact ≥ 90%.
- Address lines: CER ≤ 5%.
- Report the 30 most common character mistakes and feed them back into Steps 10–13 (fonts, degradation, coverage).

**Done when:** checks pass. Save `models/bn_rec_v1/`.

### Step 17. Check the English recognizer

1. Run the pinned pretrained English recognizer (Step 3) on real **val** crops of `name_en`, `dob`, `nid_no`, `blood_group`.
2. When decoding `nid_no` and `dob`, **limit the allowed characters**:
   - `nid_no`: digits only, spaces removed.
   - `dob`: digits, month names, space.
   - `blood_group`: A, B, O, +, −.

   This is done in our code after decoding. Characters outside the allowed set lower the confidence and trigger review.
3. If targets from Step 7 are met → **keep it as is.**
4. If not → fine-tune it the same way as Step 16b/16c, with 50,000 synthetic English lines (names, dates, NID numbers in card fonts) + real English train lines, keeping its original English dictionary.

**Done when:** English fields meet their targets on val.

### Step 18. Export everything to ONNX

```bash
# YOLOv8
yolo export model=models/card_pose_v1.pt format=onnx imgsz=640 opset=17
yolo export model=models/fields_v1.pt   format=onnx imgsz=1024 opset=17

# PaddleOCR (repeat for Bangla rec, English rec, text detection)
python tools/export_model.py -c configs/bn_rec.yml \
  -o Global.pretrained_model=models/bn_rec_v1/best_accuracy \
     Global.save_inference_dir=models/bn_rec_v1/inference
paddle2onnx --model_dir models/bn_rec_v1/inference \
  --save_file models/bn_rec_v1.onnx --opset_version 14
```

**Parity check:** run 500 val images through both the original and the ONNX version. Box positions must match within 1 px, and text must be identical in ≥ 99.9% of cases.

**Done when:** all five ONNX files pass the parity check.

---

## Part G: Build the Pipeline

All code in `nid/`. Each module gets unit tests. Each step below is one module.

### Step 19. Input handling and quality check (`quality.py`)

For each uploaded image:
1. Reject if not JPEG/PNG, or larger than 10 MB.
2. Apply EXIF rotation, then strip all EXIF data.
3. Reject if the short side is under 720 px.
4. Run the card model (Step 14). Reject if:
   - no card, or more than one card
   - card confidence < 0.6
   - card covers < 20% of the image
   - the front image is not a `*_front` class, or the back image is not a `*_back` class
   - front and back are different card types (smart vs old)
5. Flatten (Step 20), then check on the flat card:
   - **Blur:** variance of Laplacian below a threshold → reject ("hold the phone still").
   - **Glare:** more than X% of pixels near pure white inside text areas → reject ("tilt the card away from the light").
   - **Too dark:** mean brightness below a threshold → reject ("move to better light").

Set all thresholds on **real val**: pick values that reject photos we cannot read while rejecting ≤ 5% of photos we can read.

Each rejection returns a clear code (`NO_CARD`, `WRONG_SIDE`, `TOO_BLURRY`, `GLARE`, `TOO_DARK`, `TOO_SMALL`) so the app can show the right message.

### Step 20. Flatten the card (`card_detector.py`)

1. Take the 4 corners from the card model.
2. Optional refinement: search for the strongest straight edge near each corner (OpenCV `findContours` / line fit in a small window). Keep the refinement only if it lowers corner error on val.
3. `cv2.getPerspectiveTransform` + `cv2.warpPerspective` to **1600 × 1009 px**, using `INTER_CUBIC`.
4. Keep the homography matrix. We need it to map boxes back to the original photo (Step 22).

### Step 21. Find fields and cut crops (`field_detector.py`)

1. Run the field model on the flat card.
2. For each class, keep the single best box. Exception: `address_bn` is one block.
3. Mark required fields that are missing as `MISSING_FIELD:<name>` and send the card to review.
4. Skip `portrait` and `signature`. Do not crop or store them.
5. Cut each text crop from the flat card with 4 px padding.

### Step 22. Read the text (`ocr.py`) and the barcode (`barcode.py`)

**Routing:**

| Fields | Model |
|---|---|
| `name_en`, `dob`, `nid_no`, `blood_group` | English recognizer + allowed-character limits (Step 17) |
| `name_bn`, `father_bn`, `mother_bn`, `spouse_bn`, `birth_place`, `issue_date` | Bangla recognizer |
| `address_bn` | PP-OCRv5 text detection inside the address crop → sort lines top to bottom → Bangla recognizer on each line → join with ", " |

**Bangla output:** `from_visual_order` (if chosen in 16a) → `normalize`.

**Confidence per field:** keep the per-character scores. Store the lowest character score and the average score. Step 25 uses both.

**Barcode:**
1. Map the `barcode` box back to the **original photo** with the inverse homography. Crop it there at full resolution. The flat card is too small for reliable PDF417 reading.
2. `zxing-cpp` with format PDF417. If it fails, retry on: a 2× upscale, a sharpened version, and a binarized version. Stop at the first success.
3. Parse the payload with a strict parser built from what we learned in Step 5. Treat it as **untrusted input**: check length, allowed characters, and expected fields. On any surprise, ignore it and flag `BARCODE_UNREADABLE`.

### Step 23. Clean and validate (`postprocess.py`)

| Field | Cleaning | Checks |
|---|---|---|
| `nid_no` | Bangla→English digits, remove spaces | Smart: `^\d{10}$`. Old: `^\d{13}$` or `^\d{17}$`. If 17 digits: first 4 digits = DOB year |
| `dob` | Parse "04 Oct 1988" style → `1988-10-04` | Real date. Not in the future. Age 18–120 |
| `issue_date` | Bangla digits → English, parse `dd/mm/yyyy` | Real date. After DOB. Not in the future. Not before 2008 |
| `blood_group` | Fix common confusions (0→O) | One of the 8 valid groups |
| `name_bn`, `father_bn`, `mother_bn`, `spouse_bn` | Normalize, trim | Only Bangla characters + spaces + `. :`. Keep the raw value. Also return the name without prefixes (মোঃ, মোছাঃ, মৃত…) and a `deceased: true` flag when মৃত is present |
| `name_en` | Trim, uppercase/titlecase as printed | Only A–Z, space, `.` |
| `birth_place` | Normalize | Fuzzy-match against the district list (rapidfuzz). If score ≥ 90, replace with the official spelling |
| `address_bn` | Normalize | Split by the printed labels: বাসা/হোল্ডিং, গ্রাম/রাস্তা, ডাকঘর (+ post code), then upazila/thana and district from the end. Fuzzy-match post office, upazila and district against the BBS list. Check that the post code belongs to that post office/district |

**Cross-checks** (each failure adds a flag):
- Barcode NID number = OCR NID number. This also proves the front and back are from the **same card**.
- Barcode DOB = OCR DOB.
- Barcode English name ≈ OCR English name (fuzzy).
- 13/17-digit NID: the district code part matches the address district. **Check the digit layout on real cards before turning this on.**
- `name_en` is a reasonable transliteration of `name_bn` (fuzzy; warning only).

### Step 24. Enhancement test (A/B)

The old README planned CLAHE + bicubic upscaling + bilateral filter on every crop. Do not add it blindly. It can break thin Bangla strokes.

1. Run the full pipeline on real val twice: raw crops vs enhanced crops.
2. Look at results overall **and** on the worst 20% of photos (blurry/dark).
3. Decide:
   - Better everywhere → enable for all crops.
   - Better only on bad crops → enable only when the crop fails a sharpness/contrast check.
   - Not better → leave it off.

Write the result in `eval/reports/enhancement_ab.md`.

### Step 25. Confidence and the review decision (`confidence.py`)

Raw model scores are often too confident, so we combine several signals per field:

| Signal | Effect |
|---|---|
| Lowest character score + average score | Base score |
| Validation check passed / failed | Fail → flag |
| Barcode agrees / disagrees / missing | Agree → strong boost. Disagree → always flag |
| Fuzzy match to official list (places) | Adds trust |
| Character outside allowed set | Flag |

**Set thresholds on real val**, per field:
- Choose the score cut-off so that among **non-flagged** values the error rate meets the Step 7 target (for example, `nid_no` wrong-but-not-flagged ≤ 0.2%).
- `nid_no` and `dob` are critical: any flag on them → `needs_review: true`, and the app must ask the user to confirm.

The `confidence` number in the JSON is the calibrated score (0–1). The review decision uses the thresholds, not a fixed 0.9.

### Step 26. Join everything (`pipeline.py`) and the output JSON

`extract(front_bytes, back_bytes) -> dict` runs Steps 19–25 in order. It must never crash. Any error becomes a clear error code.

**Output:**
```json
{
  "status": "ok",
  "card_type": "old",
  "nid_number":    {"value": "8524206237489", "confidence": 0.995, "source": "ocr+barcode"},
  "name_bn":       {"value": "মোছাঃ ফাতেমা বেগম", "value_clean": "ফাতেমা বেগম", "confidence": 0.96},
  "name_en":       {"value": "Mst Fatema Begum", "confidence": 0.98},
  "father_name":   {"value": "মৃত মকবুল হোসেন", "value_clean": "মকবুল হোসেন", "deceased": true, "confidence": 0.93},
  "mother_name":   {"value": "মোছাঃ মনোয়ারা বেগম", "value_clean": "মনোয়ারা বেগম", "confidence": 0.94},
  "spouse_name":   null,
  "date_of_birth": {"value": "1988-10-04", "confidence": 0.99, "source": "ocr+barcode"},
  "blood_group":   {"value": "O+", "confidence": 0.97},
  "birth_place":   {"value": "ঢাকা", "confidence": 0.95},
  "issue_date":    {"value": "2022-03-19", "confidence": 0.90},
  "address": {
    "raw": "বাসা/হোল্ডিং: ৩/১, গ্রাম/রাস্তা: শাহজাহান রোড, ডাকঘর: মোহাম্মদপুর - ১২০৭, ...",
    "house": "৩/১", "village_road": "শাহজাহান রোড",
    "post_office": "মোহাম্মদপুর", "post_code": "1207",
    "upazila_thana": "...", "district": "ঢাকা",
    "confidence": 0.88
  },
  "flags": ["low_confidence_address"],
  "needs_review": true,
  "model_versions": {"card": "card_pose_v1", "fields": "fields_v1", "bn_rec": "bn_rec_v1", "en_rec": "<pinned name>"}
}
```
On rejection:
```json
{"status": "rejected", "side": "back", "reason": "TOO_BLURRY"}
```

(The sample values above are illustrative.)

---

## Part H: Test, Ship, Improve

### Step 27. Final evaluation and the improvement loop

1. Run `evaluate.py` on the **frozen test set**. Save `eval/reports/test_v1.md`.
2. If a target is missed, look at the 50 worst cases and sort each by cause:

   | Cause | Go back to |
   |---|---|
   | Card not found / bad corners | Step 12 (more backgrounds, angles) → Step 14 |
   | Field box wrong or cut off | Step 12 / 11 (template accuracy) → Step 15 |
   | Bangla misread | Steps 10, 13 (fonts, degradation, coverage) → Step 16 |
   | English misread | Step 17 |
   | Wrong value with high confidence | Step 25 (thresholds) |
   | Photo was unreadable | Step 19 (quality thresholds, app guidance) |

3. Fix, retrain, and re-check on **val**. Only re-run on **test** for a release decision. Do not tune against test.

### Step 28. Build the service

1. `api/main.py` (FastAPI):
   - `POST /v1/extract`: multipart `front`, `back` → JSON from Step 26.
   - `GET /health`: model files loaded, versions.
2. Load all ONNX models **once** at startup. Use `onnxruntime` CPU with thread count tuned per node.
3. Images stay in memory only. Never write them to disk. Delete buffers after the response.
4. Logs contain request ID, timings, flags, model versions. **No names, numbers, or images in logs.**
5. `Dockerfile` based on `python:3.11-slim` with `env-serve` requirements and the `models/` folder copied in.
6. Load test: target p95 ≤ 1.5 s per card at the expected peak load, on the chosen CPU node size.

### Step 29. App integration

What the gpay app needs to do (app team):
1. **Camera screen:** card-shaped frame guide. Take the photo automatically when the card fills the frame and the phone is steady. Separate front and back captures, and say which side is next.
2. **Optional on-phone checks** (blur, brightness) for faster feedback. The server always checks again.
3. Send both images over TLS 1.2+ (certificate pinning) to `/v1/extract`.
4. On `rejected`: show the message for the `reason` code and retake that side.
5. On `ok`: show the review screen.
   - All fields are pre-filled.
   - Fields in `flags` or with `needs_review` are highlighted.
   - NID number and DOB must be confirmed by the user when flagged.
   - Send corrected values back with the original JSON. This is our most valuable signal for improvement (Step 31).

### Step 30. Security and launch checklist

- [ ] Encryption at rest (AES-256, keys in a KMS/HSM) for any stored data; TLS in transit.
- [ ] Data retention period confirmed by Compliance and enforced automatically.
- [ ] Access to real NID data limited to named people, all access logged.
- [ ] Barcode parser fuzz-tested with random and broken input.
- [ ] Upload limits (size, count, rate) in place.
- [ ] **YOLOv8 license decision made.** YOLOv8 is AGPL-3.0, including models trained with it. Before production, either (a) buy an Ultralytics Enterprise license, or (b) accept AGPL terms for the service source. Prototyping and training do not need this decision. Production does.
- [ ] All other licenses checked and listed in `LICENSES.md`: PaddleOCR + weights, zxing-cpp, OpenCV, onnxruntime, albumentations version, every font, every corpus.
- [ ] Final test report signed off by Engineering and Compliance.
- [ ] Shadow run: the service runs on real traffic without affecting users, and results are compared with manual checks before switching on.

### Step 31. After launch

1. **Monitor daily:** rejection rate by reason, review rate, per-field average confidence, latency. Alert on sudden changes, which usually mean a new phone, new card print, or a bug.
2. **Learn from user corrections:** fields users changed on the review screen show where models fail. With consent, add those cases to the train set and repeat Steps 14–16 and 25.
3. **Re-test** on a fresh consented sample set every quarter.
4. Version every model (`*_v2`, `*_v3`). Each new version must beat the previous one on the frozen test set before release.

---

## Summary: Data Counts

| Data | Count | Used in |
|---|---|---|
| Real cards (front + back) | 300 minimum, 600 target; split 50% train / 15% val / 35% test | Steps 4–6 |
| Real photos per card | 2–3 | Step 4 |
| Synthetic card scenes (card model) | 8,000 + 500 val | Steps 12, 14 |
| Synthetic flat cards (field model) | 8,000 + 500 val | Steps 12, 15 |
| Synthetic Bangla lines | 50,000 pilot; 500,000 full (300,000 min); 10,000 val | Steps 13, 16 |
| Real Bangla lines (from real train cards) | about 2,000–5,000 | Step 16c |
| Synthetic English lines (only if needed) | 50,000 | Step 17 |
| Name corpus | 5,000+ first names, 1,000+ second parts | Step 9 |
| Place corpus | full BBS geocode + post office list | Steps 9, 23 |

## Summary: Models

| Job | Model | Starts from | Runs in production as |
|---|---|---|---|
| Card type, side, 4 corners | YOLOv8s-pose | `yolov8s-pose.pt` | ONNX |
| Field boxes | YOLOv8s | `yolov8s.pt` | ONNX |
| English text | PaddleOCR PP-OCRv5 English recognizer | pretrained (unchanged unless Step 17 fails) | ONNX |
| Bangla text | PaddleOCR PP-OCRv5 mobile recognizer + our Bangla dictionary | PP-OCRv5 mobile rec backbone | ONNX |
| Address line split | PaddleOCR PP-OCRv5 mobile text detector | pretrained, unchanged | ONNX |
| Barcode | zxing-cpp (PDF417) | — | Python library |

## Summary: Order of Work

```
1 Repo cleanup → 2 Environments → 3 Pin models
→ 4 Real data collection → 5 Field list + barcode check → 6 Labeling
→ 7 Evaluation tool + baseline
→ 8 Bangla text utils → 9 Corpora → 10 Fonts
→ 11 Templates → 12 Synthetic cards → 13 Synthetic text lines
→ 14 Card model → 15 Field model → 16 Bangla recognizer → 17 English check → 18 ONNX export
→ 19–26 Pipeline modules
→ 27 Final test + fix loop → 28 Service → 29 App integration → 30 Launch checklist → 31 Monitor
```

Steps 8–10 can run in parallel with Steps 4–6. Labeling (Step 6) is slow, and the text tools do not need real data yet.
