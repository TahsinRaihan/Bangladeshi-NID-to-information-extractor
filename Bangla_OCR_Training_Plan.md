# Bangla OCR Training Plan (PaddleOCR)

This document explains, step by step, how we train the **Bangla text recognizer**. It is the detailed version of Steps 13 and 16 in [NID_Execution_Plan.md](NID_Execution_Plan.md).

**What the recognizer does:** it gets **one cropped line of Bangla text** (cut out by the YOLOv8 field model) and returns the text.

**Fields it reads:** `name_bn`, `father_bn`, `mother_bn`, `spouse_bn`, `birth_place`, `issue_date`, and each line of `address_bn`.

English fields (`name_en`, `dob`, `nid_no`, `blood_group`) use PaddleOCR's pretrained English model and are **not** covered here.

---

## Part 1: The Approach in Short

1. **We train on text lines, not full cards.** The recognizer only ever sees one line, so we generate line images directly. This is faster and gives much more variety than rendering 50k–100k full cards and cutting them up. Full synthetic cards are only needed for YOLO.
2. **Volume is not the main lever.** Accuracy comes from these, in order:
   1. **Real crops** for fine-tuning (even 2,000–5,000 lines help a lot)
   2. **Fonts that look like the real card print**
   3. **Damage that looks like real phone photos** (blur, glare, lamination haze, low resolution)
   4. **Character coverage**: every conjunct seen enough times
3. **We fine-tune; we do not train from scratch.** We start from a PaddleOCR PP-OCRv5 mobile recognizer, preferably the **Devanagari** one. Hindi script shares Bangla's look: the top line (মাত্রা), vowel signs around letters, stacked conjuncts.
4. **We judge every decision on real val crops**, never on synthetic data alone.

**Data at a glance:**

| Set | Lines | Used in |
|---|---|---|
| Synthetic line strips | 400,000 | Stage 2 |
| Synthetic crops cut by YOLO from synthetic cards | 50,000 | Stage 2 |
| Real train crops | 2,000–5,000 | Stage 3 |
| Real val crops | ~1,000 | Picking the best checkpoint |
| Synthetic val | 5,000 | Bug check only |
| Real test crops | all test-card lines | Final numbers only (frozen) |
| Targeted "hard" lines | 20,000–50,000 | Stage 4 |

**Training stages at a glance:**

| Stage | What | Data | Time (1× 24 GB GPU) |
|---|---|---|---|
| 0 | Smoke test: can the model memorize 200 lines? | 200 lines | ~30 min |
| 1 | Pilot: Unicode order vs visual order labels | 50,000 synthetic | ~1 day total |
| 2 | Main training | 450,000 synthetic | 1–2 days |
| 3 | Fine-tune with real crops | 70% synthetic + 30% real | a few hours |
| 4 | Fix the top mistakes, then repeat Stage 3 | + 20k–50k targeted lines | a few hours per round |

---

## Part 2: Setup

### Step 1. Environment

- Use **Linux or WSL2**. Paddle GPU training and Bangla text rendering both work much better there than on plain Windows.
- Create the `env-paddle` environment:
  ```bash
  pip install paddlepaddle-gpu==<pinned 3.x version>
  git clone https://github.com/PaddlePaddle/PaddleOCR.git
  cd PaddleOCR && git checkout <pinned release tag>
  pip install -r requirements.txt
  pip install pillow albumentations opencv-python rapidfuzz   # albumentations, NOT albumentationsx (AGPL)
  ```
- **Pin every version** in `requirements/env-paddle.txt` once it works.
- Check Bangla text shaping:
  ```python
  from PIL import features
  assert features.check("raqm"), "Pillow cannot shape Bangla. Conjuncts will render broken."
  ```

### Step 2. Download the starting weights

- Download the **training weights** (`.pdparams`), **not** the inference model. They are listed in the PaddleOCR model list for the pinned version.
- Pick the first one that exists:
  1. An official **Bengali** PP-OCRv5 recognizer (if PaddleOCR has added one)
  2. **`devanagari_PP-OCRv5_mobile_rec`**
  3. **`PP-OCRv5_mobile_rec`** (general)
- Save to `models/pretrained/<name>/` and write the name, version and link in `models/MODELS.md`.

**Done when:** the environment installs cleanly, the raqm check passes, and the weights are saved.

---

## Part 3: Bangla Text Tools

### Step 3. Write `nid/bangla_text.py`

This file is used by **everything**: data generation, labeling, training, evaluation and the live service. Every function has unit tests in `tests/test_bangla_text.py`.

**3a. `normalize(text)`.** Makes the same text always look the same in Unicode.
- Unicode NFC.
- Pick **one** form for য়, ড়, ঢ় (single codepoint, or base letter + ়) and always convert to it.
- Treat ৎ and "ত্ + ZWJ" the same way every time.
- Remove zero-width characters (ZWJ U+200D, ZWNJ U+200C).
- Turn every run of spaces into one space. Trim the ends.
- Check `bnunicodenormalizer` (Bengali.AI) as a base. Verify its license first.

**3b. `to_visual_order(text)` and `from_visual_order(text)`.** These fix the vowel-sign order problem.
- **The problem.** ি, ে, ৈ are **drawn on the left** of their letter but **stored after it** in Unicode. ো and ৌ are drawn on **both sides**. PaddleOCR's main output (CTC) reads strictly left to right, so this order mismatch causes errors.
- **`to_visual_order`:**
  1. Split ো → ে + া and ৌ → ে + ৗ.
  2. Find each ি, ে, ৈ and move it to **before** the consonant cluster it belongs to.
     - A cluster is: a consonant + optional ়, followed by any number of `্ + consonant (+ ়)`.
     - Example: `কি` → `িক`. `ক্ষি` → `িক্ষ`. `র্কি` → `ির্ক`. `কো` → `েকা`.
- **`from_visual_order`:** the exact reverse. Move each ি, ে, ৈ to after the cluster that follows it, then merge ে + া → ো and ে + ৗ → ৌ.
- **Required test:** run both on **every line of the full corpus** (Step 4). The result must be `from_visual_order(to_visual_order(x)) == x` for **100%** of lines.

**3c. `bn_to_ascii_digits(text)`.** ০১২৩৪৫৬৭৮৯ → 0123456789. Used in post-processing, **not** on labels (labels keep the digits as printed).

**Done when:** all tests pass, including the 100% round-trip test.

---

## Part 4: Build the Data

### Step 4. Text corpora (`data/corpora/`)

Write the source and license of each list in `data/corpora/SOURCES.md`.

| List | Size | Source |
|---|---|---|
| Bangla first names (male + female) | 5,000+ | Public Bangladeshi name lists |
| Bangla family names / second parts | 1,000+ | Same |
| Name prefixes | all common | মোঃ, মোছাঃ, মোসাম্মৎ, মৃত, শেখ, সৈয়দ, ডাঃ, আলহাজ্ব… |
| Places: division, district, upazila/thana, union, post office + post code | full list | BBS geocode data |
| Village and road names | 5,000+ | Public village lists + made-up road names ("শাহজাহান রোড", "৩/১ লেক সার্কাস") |
| General Bangla text | 50,000+ sentences | Bangla Wikipedia or another open text source |

### Step 5. Choose and test fonts

1. Collect these Unicode fonts: **Nikosh, SolaimanLipi, Kalpurush, Siyam Rupali, Noto Sans Bengali, Noto Serif Bengali, Hind Siliguri, Mukti**. Check each license.
2. Add **SutonnyMJ**. It is **not** a Unicode font; it uses Bijoy encoding. To draw with it:
   - convert the Unicode text to Bijoy with a converter script
   - draw the Bijoy text with SutonnyMJ
   - **keep the label in Unicode**
3. Render a **test page** in every font with: ক্ষ জ্ঞ ন্ত স্ট ক্ষ্ম ন্ত্র র্কি ক্যা প্র কো কৌ মোছাঃ ড় য় ৎ. A Bangla reader checks it by eye. Drop any font that renders wrongly.
4. Place renders next to **real crops** and pick the **2–3 closest fonts** (likely SutonnyMJ, Nikosh, SolaimanLipi). These are the **main fonts**.

### Step 6. Generate synthetic line images (`data_gen/generate_ocr_strips.py`)

For each line, the generator does five things.

**1. Pick the text type:**

| Text type | Share | How |
|---|---|---|
| Names | 30% | Optional prefix + first name + optional family name. Example: `মোছাঃ ফাতেমা বেগম`, `মৃত মকবুল হোসেন` |
| Address lines | 30% | Build a full address in the card's pattern: `বাসা/হোল্ডিং: ৩/১, গ্রাম/রাস্তা: শাহজাহান রোড, ডাকঘর: মোহাম্মদপুর - ১২০৭, মোহাম্মদপুর, ঢাকা`. Then break it into lines the way the card does (by width) |
| Short fields | 10% | District names (birth place), Bangla dates like `১৯/০৩/২০২২` |
| Coverage text | 15% | Phrases from general text, **chosen to contain rare conjuncts** |
| Hard cases | 15% | Words full of ি ে ৈ ো ৌ, reph (র্), ya-phala (্য), ra-phala (্র), ক্ষ জ্ঞ ন্ত স্ট ক্ষ্ম, and look-alike pairs ব/র, ড/ড়, য/য়, ং/ঃ |

**Length cap:** after normalize (and visual order, if used), **no label may be longer than 68 Unicode characters** (`max_text_length` 70 minus the 2 start/end tokens of the NRTR head). Cut long address lines at a comma or space. See the CTC rule in Step 10.

**2. Draw the text:**
- Font: 70% one of the main fonts, 30% one of the others.
- Text height 24–64 px. Small random letter spacing, boldness and ink darkness.
- Text color: near-black, with small color variation.
- Background: a random patch cut from the **real card templates** (smart card pattern, old card paper, yellowed lamination).

**3. Crop like YOLO would:**
- Padding 0–10 px on each side.
- In 10% of lines, cut 1–3 px into the text on one side.
- Rotation ±3°, slight shear.

**4. Damage.** About 10% stay clean; the rest are light (1–3 effects), medium (3–4) or heavy (4–6). Exact settings and the mix are in `data_gen/degrade.py` (`LEVELS`, `LEVEL_MIX`); a line that ends up unreadable is redone one level lighter. The effects, most important first:

| Damage | Setting |
|---|---|
| Low resolution | Shrink so text height is 12–20 px, then scale back up |
| Blur | Motion blur (kernel 3–9) or defocus (radius 1–3) |
| Glare / lamination | White streaks or spots across the text; a milky low-contrast layer |
| JPEG | Quality 30–90 |
| Light | Uneven brightness, soft shadows, low light (gamma) |
| Noise | Gaussian / sensor noise |
| Fading | Lower ink contrast, yellow tint (old cards) |

**5. Save** the image as `data/ocr/synth/images/<split>_<id>.jpg` and write one label line (format in Step 8) to **two** label files for the same images: `synth_<split>.txt` (Unicode order) and `synth_<split>_visual.txt` (visual order), so the Stage 1 pilot compares both on identical images.

**How many:**
- Pilot: **50,000**.
- Full: **400,000** (grow only if real-val keeps improving).
- Synthetic val: **5,000** (separate generator seed).

### Step 7. YOLO-cut crops and real crops

**7a. Synthetic crops cut by YOLO (50,000 lines).**
- Run the trained **YOLOv8 field model** on synthetic full cards (from Execution Plan Step 12).
- Cut the predicted Bangla boxes. Address boxes are split into lines with the PP-OCRv5 text detector, exactly like the live pipeline.
- The label is the text the card generator drew in that field. Match by box position. Skip crops where the predicted box misses part of the true box.
- **Why:** the recognizer learns the **exact crop style** it will get in production.

**7b. Real crops (train / val / test).**
- Cut with the same field model + line split from **real** cards, keeping the card's split (train / val / test). **All lines from one card stay in one split.**
- Type the exact text in CVAT or Label Studio. Rules:
  - type exactly what is printed, including prefixes (মোঃ, মৃত)
  - Bangla digits stay Bangla
- Once a model exists, pre-fill with its output and let people correct.
- A second person checks 20% of lines.

### Step 8. Write labels in PaddleOCR format

**Label pipeline, the same for every line (synthetic and real):**
```
raw text → normalize() → to_visual_order() [only if Stage 1 picks it] → write label
```

**Label file format:** one line per image, path and text separated by **one TAB**:
```
synth/images/pilot_000001.jpg	মোছাঃ ফাতেমা বেগম
synth/images/pilot_000002.jpg	বাসা/হোল্ডিং: ৩/১, গ্রাম/রাস্তা: শাহজাহান রোড,
synth/images/pilot_000003.jpg	১৯/০৩/২০২২
```
(If visual order is used, the label text is stored in visual order.)

Rules:
- UTF-8 **without BOM**, **LF** line endings.
- Paths are relative to `data_dir` in the config.
- No TAB or newline inside a label.
- Always write files like this, even on Windows:
  ```python
  with open(path, "w", encoding="utf-8", newline="\n") as f:
      f.write(f"{rel_path}\t{label}\n")
  ```

**Folder layout:**
```text
data/ocr/
├── synth/        images/  synth_<split>.txt  synth_<split>_visual.txt  synth_<split>.meta.tsv  (split: pilot, train, val, smoke)
├── yolo_crops/   images/  yolo_train.txt
├── real/         images/  real_train.txt  real_val.txt  real_test.txt
└── hard/         images/  hard_train.txt          (Stage 4)
```

### Step 9. Build the dictionary (`data_gen/build_dict.py` → `data_gen/ben_dict.txt`)

- **Built by script from all final training labels.** Never written by hand.
- One character per line. Sorted. No duplicates. No blank lines. **No space line**: `use_space_char: true` adds the space.
- UTF-8 without BOM.
- It will contain:
  - Bangla letters, vowel signs, ্, ়, ং ঃ ঁ, ৎ
  - Bangla digits ০–৯ and English digits 0–9
  - Punctuation from the cards: `: - / , . ( ) '`
- With visual order, ো and ৌ will **not** appear in the dictionary (they are split). That is correct.
- **The same dictionary file is used for training, evaluation, export and inference.** If it changes, retrain.

```python
# data_gen/build_dict.py (sketch)
chars = set()
for path in label_files:
    with open(path, encoding="utf-8") as f:
        for line in f:
            _, label = line.rstrip("\n").split("\t", 1)
            chars.update(label)
chars.discard(" ")
with open("data_gen/ben_dict.txt", "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(sorted(chars)) + "\n")
```

### Step 10. Check the data before every training run

**`data_gen/check_labels.py`.** Training does not start unless it passes.

| Check | Why |
|---|---|
| Every label character is in `ben_dict.txt` | Unknown characters are dropped or the sample is skipped silently |
| Label length ≤ 68 (`max_text_length` 70 − 2) | Longer labels are **silently dropped** by Paddle (the NRTR head drops labels ≥ `max_text_length` − 1) |
| No empty labels | |
| Image exists, opens, height ≥ 10 px | |
| No BOM in any file, no `\r` anywhere | Windows encoding bugs |
| Exactly one TAB per line | |
| No image path appears in two splits | Data leak |

**`data_gen/check_coverage.py`.**
- Every Bangla character (the 71 in `LABEL_CHARS`, `nid/bangla_text.py`) appears **≥ 2,000 times** in the training labels.
- Every other label character (English digits, `: - / , . ( ) '`) appears **≥ 500 times**.
- Every conjunct that is common in the corpus (**≥ 20 times** in `data/corpora`) appears **≥ 200 times**. One-off conjuncts from foreign names on Wikipedia are not required.
- These minimums are for the full set (~400,000 lines). For the 50,000-line pilot, run with `--scaled` (minimums shrink in proportion).
- If not, generate more coverage/hard lines and run again.
- Labels may only contain `LABEL_CHARS` (what can be on a card). `build_dict.py` refuses anything else.

**The CTC rule (why `max_text_length` is 70 and labels are at most 68):**
- The model makes about **image width ÷ 8** predictions per line. At width 640 that is **80**.
- A label longer than that **cannot** be produced. Accuracy for those lines is always 0.
- Bangla uses several codepoints per visible letter (ক্ষ = 3).
- So: width **640** and `max_text_length` **70** (leaving room for repeated letters).
- The NRTR head (the 2nd head in PP-OCRv5) adds a start and an end token and silently drops labels of `max_text_length` − 1 characters or more, so labels are capped at **68**.

**Done when:** both checkers pass on all label files.

---

## Part 5: Training

### Step 11. The config (`configs/bn_rec.yml`)

Copy `configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml` from the pinned PaddleOCR checkout. **Keep everything else as it is** and change only the keys below.

```yaml
Global:
  epoch_num: 30
  save_model_dir: ./output/bn_rec
  eval_batch_step: [0, 2000]              # evaluate every 2,000 iterations
  cal_metric_during_train: true
  pretrained_model: ./models/pretrained/devanagari_PP-OCRv5_mobile_rec/best_accuracy   # .pdparams without extension
  checkpoints:                            # leave EMPTY. Only for resuming our own run
  character_dict_path: ./data_gen/ben_dict.txt
  max_text_length: &max_text_length 70
  use_space_char: true
  d2s_train_image_shape: [3, 48, 640]

Optimizer:
  lr:
    name: Cosine
    learning_rate: 0.0005                 # for batch 128. Scale with batch size (64 -> 0.00025)
    warmup_epoch: 2

Architecture:
  Head:
    head_list:
      # CTCHead: keep as is
      - NRTRHead:
          max_text_length: *max_text_length   # must match Global

Train:
  dataset:
    data_dir: ./data/ocr/
    label_file_list:
      - ./data/ocr/synth/synth_train.txt
      - ./data/ocr/yolo_crops/yolo_train.txt
  sampler:
    scales: [[640, 32], [640, 48], [640, 64]]  # was 320 wide in the stock file
    first_bs: &bs 128                          # lower if GPU memory runs out

Eval:
  dataset:
    data_dir: ./data/ocr/
    label_file_list:
      - ./data/ocr/real/real_val.txt     # judge on REAL data
    transforms:
      # in the RecResizeImg step:
      - RecResizeImg:
          image_shape: [3, 48, 640]
```

If the pinned version names a key differently, keep the **meaning** of each change. Do not copy the key blindly.

### Step 12. Stage 0: Smoke test (~30 minutes)

**Goal:** prove the whole pipeline (labels, dictionary, config, loading) works before spending GPU days.

1. Make `smoke.txt` with **200** synthetic lines.
2. Train **and** evaluate on that same file:
   ```bash
   python tools/train.py -c configs/bn_rec.yml -o \
     Train.dataset.label_file_list=[./data/ocr/synth/smoke.txt] \
     Eval.dataset.label_file_list=[./data/ocr/synth/smoke.txt] \
     Global.epoch_num=150 Global.eval_batch_step=[0,100] \
     Optimizer.lr.learning_rate=0.001 Optimizer.lr.warmup_epoch=0 \
     Train.sampler.first_bs=32
   ```
3. **Pass:** `acc` reaches **≥ 95%** on these 200 lines.
4. **Fail:** go to the checklist in Part 6. Do not continue until it passes.

**Expected log message:** a warning that some head weights were not loaded because their shape doesn't match. This is normal: our dictionary differs from the pretrained one.

### Step 13. Stage 1: Pilot (~1 day GPU total)

**Goal:** decide the label order once, with real evidence.

1. Make two copies of the 50k pilot labels:
   - **A:** normalized Unicode order
   - **B:** normalized + `to_visual_order`
2. Build a dictionary for each and train each for **10 epochs** with the Step 11 config.
3. Run both on `real_val.txt` with **our own** scoring script (`eval/evaluate_rec.py`). For B, apply `from_visual_order` to the output first. Then `normalize` both prediction and truth and compute CER and exact match.
4. Look at the score overall **and** on lines containing ি ে ৈ ো ৌ.
5. **Keep the winner for all later stages.** Write the result in `eval/reports/bn_rec_pilot.md`.

### Step 14. Stage 2: Main training (1–2 days GPU)

```bash
python tools/train.py -c configs/bn_rec.yml
```

- Data: 400k synthetic strips + 50k YOLO-cut crops.
- About **30 epochs**.
- **Watch these in the log:**
  - `loss` should fall steadily. If it jumps up or goes to `nan`, lower the learning rate.
  - **`norm_edit_dis`** on real val is the main signal. It rises before `acc` does. `acc` is whole-line exact match and can stay near 0 for the first epochs on long Bangla lines even when training is working.
- **Stop early** if real-val `norm_edit_dis` does not improve for 5 evaluations in a row.
- Paddle saves the best checkpoint by `acc` as `output/bn_rec/best_accuracy`. Also keep the latest checkpoints and pick by **our** CER script on real val.
- Also run the synthetic val set separately:
  ```bash
  python tools/eval.py -c configs/bn_rec.yml -o \
    Global.checkpoints=./output/bn_rec/best_accuracy \
    Eval.dataset.label_file_list=[./data/ocr/synth/synth_val.txt]
  ```
- **How to read the two scores:**

  | Synthetic val | Real val | Meaning | Action |
  |---|---|---|---|
  | High | High | Good | Continue |
  | High | Low | Synthetic data doesn't look real enough | Improve fonts, damage, backgrounds (Steps 5–6) |
  | Low | Low | Model or data problem | Part 6 checklist |

### Step 15. Stage 3: Fine-tune with real crops

1. Start from the best Stage 2 model. Use `pretrained_model` here too, since this is a new run.
2. Learning rate **0.0001**, warmup 1 epoch, **10–20 epochs**.
3. **Mix: 70% synthetic, 30% real** in every epoch. Use `ratio_list`, which samples a share of each label file per epoch:
   ```yaml
   Train:
     dataset:
       label_file_list:
         - ./data/ocr/synth/synth_train.txt
         - ./data/ocr/yolo_crops/yolo_train.txt
         - ./data/ocr/real/real_train.txt
       ratio_list: [r_synth, r_synth, 1.0]
   ```
   Pick `r_synth` so synthetic lines are about 2.3× the real lines per epoch:
   ```
   r_synth = (real_lines × 2.33) / (synthetic_lines + yolo_lines)
   # example: real 4,000 lines, synthetic 450,000 → r_synth ≈ 0.021
   ```
   Every epoch then has ~4,000 real + ~9,300 synthetic lines. Run more epochs (until real val stops improving) rather than repeating real lines many times.
4. Pick the best checkpoint by **our** CER on real val.

### Step 16. Stage 4: Fix the top mistakes (repeat as needed)

1. Run the Stage 3 model on real val and list the **30 most common character confusions** (for example ব→র, ড়→ড, missing ্য). `eval/evaluate_rec.py` prints this table.
2. For each, find the cause:
   - **Rare character or conjunct** → more coverage/hard lines containing it
   - **Font mismatch** → add or adjust fonts
   - **Damage type missing** (e.g. strong glare) → add it to the generator
   - **Bad crops** → fix the field model or line split, not the recognizer
3. Generate **20,000–50,000** targeted lines into `data/ocr/hard/`.
4. Repeat Stage 3 with `hard_train.txt` added to the synthetic share.
5. **Stop** when targets are met or two rounds in a row give no gain.

### Step 17. Final test, export, and use in the pipeline

1. **Final test:** run once on `real_test.txt` with `eval/evaluate_rec.py`. Save `eval/reports/bn_rec_test_v1.md`. Do not tune anything on this set.
2. **Export:**
   ```bash
   python tools/export_model.py -c configs/bn_rec.yml -o \
     Global.pretrained_model=./output/bn_rec_ft/best_accuracy \
     Global.save_inference_dir=./models/bn_rec_v1/inference
   paddle2onnx --model_dir ./models/bn_rec_v1/inference \
     --save_file ./models/bn_rec_v1.onnx --opset_version 14
   ```
3. **Inference rules** (this prevents "works in training, garbage in production"):
   - Use **our** `ben_dict.txt`, `use_space_char = true`, and image height 48 with width scaled by aspect ratio (max 640).
   - After decoding: `from_visual_order()` (if used) → `normalize()`.
   - Keep per-character scores for the confidence step.
4. **Parity check:** 500 real val crops through the Paddle model and the ONNX model. Text must be identical for ≥ 99.9%.

**Targets on real val (then confirmed on real test):**

| Field | Target |
|---|---|
| Name lines (`name_bn`, `father_bn`, `mother_bn`, `spouse_bn`) | CER ≤ 2%, exact ≥ 90% |
| Address lines | CER ≤ 5% |
| `birth_place` | exact ≥ 95% (before fuzzy match to district list) |
| `issue_date` (Bangla digits) | exact ≥ 98% |

---

## Part 6: "Accuracy is 0.00" Checklist

Go through this list in order. Most cases are one of the first five.

| # | Symptom / cause | Check | Fix |
|---|---|---|---|
| 1 | Dictionary has a BOM, blank lines, or a wrong path → labels encode to nothing → samples skipped | Open `ben_dict.txt` in a hex viewer. The first bytes must not be `EF BB BF`. Check the path in the log | Rebuild with `build_dict.py` |
| 2 | Label characters missing from the dictionary | `check_labels.py` | Rebuild dictionary from **final** labels (after visual order) |
| 3 | Labels longer than `max_text_length` → silently dropped (sometimes the whole val set) | `check_labels.py` | Cap in generator; max 68 (`max_text_length` − 2) |
| 4 | `max_text_length` larger than width ÷ 8 | Config | Width 640, max length ≤ 70 |
| 5 | Labels written with `\r\n` or a non-UTF-8 encoding (Windows) | `check_labels.py` | `encoding="utf-8", newline="\n"` |
| 6 | Truth and prediction normalized differently (e.g. composed vs decomposed য়) | Compare codepoints of one "wrong" line that looks right | Same `normalize()` everywhere |
| 7 | Learning rate too high → model outputs only empty strings | Predictions in log are empty; loss flat or `nan` | Warmup 2 epochs, lower LR |
| 8 | Used `checkpoints` instead of `pretrained_model` | Config | Use `pretrained_model`; leave `checkpoints` empty |
| 9 | Downloaded the inference model instead of training weights | File is not `.pdparams` | Download training weights |
| 10 | Eval image width differs from train width | Config `Eval` `RecResizeImg` | Same `[3, 48, 640]` |
| 11 | Only `acc` is watched on long lines early in training | Look at `norm_edit_dis` | Be patient if `norm_edit_dis` is rising |
| 12 | In production: wrong dictionary, `use_space_char` mismatch, or no `from_visual_order` | Run one known crop through the service | Use exactly the same settings as training |

**Golden rule:** if the Stage 0 smoke test does not pass, nothing else will. Always re-run it after changing the config, the dictionary, or the label format.

---

## Part 7: Files This Plan Creates

| File | Purpose |
|---|---|
| `nid/bangla_text.py` | `normalize`, `to_visual_order`, `from_visual_order`, `bn_to_ascii_digits` |
| `tests/test_bangla_text.py` | Unit tests + 100% round-trip test |
| `data/corpora/*` + `SOURCES.md` | Names, places, general text, with licenses |
| `data_gen/fonts/` | Font files (gitignored if the license forbids sharing) |
| `data_gen/generate_ocr_strips.py` | Synthetic line images + labels |
| `data_gen/cut_yolo_crops.py` | YOLO-cut crops from synthetic cards |
| `data_gen/build_dict.py` → `ben_dict.txt` | Dictionary |
| `data_gen/check_labels.py`, `check_coverage.py` | Pre-training checks |
| `configs/bn_rec.yml` | PaddleOCR config |
| `eval/evaluate_rec.py` | CER, exact match, confusion table on real crops |
| `eval/reports/bn_rec_*.md` | Pilot, training and test results |
| `models/bn_rec_v1/`, `models/bn_rec_v1.onnx` | Final model |
