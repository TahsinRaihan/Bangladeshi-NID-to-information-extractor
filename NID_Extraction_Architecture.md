# Self-Hosted Bangladeshi NID Information Extraction Pipeline
### Technical Architecture and Implementation Plan for the gpay MFS App

| | |
|---|---|
| **Audience** | Engineering leadership, Compliance, Product |
| **Scope (this phase)** | NID front/back photo to structured JSON: extract all printed text fields with confidence scores |
| **Out of scope (this phase)** | Selfie liveness and face matching. The portrait is detected only so it can be ignored during text extraction |
| **Status** | Proposal for approval |

> **Note on figures:** Model licenses, repository terms, latency and hardware numbers are planning estimates. Legal must re-verify every license (code and pretrained weights) at the version actually adopted, and Engineering must benchmark latency on real hardware before committing to SLAs.

---

## 1. Problem Statement & Domain Challenges

### 1.1 Card Format Variability

| Attribute | Smart NID | Old Laminated NID |
|---|---|---|
| NID number | 10 digits | 13 digits or 17 digits (17 = 4-digit birth year + 13) |
| Sides used | Front + back | Mostly front; some issues carry address or other details on the back |
| Machine-readable data | 2D barcode (PDF417-style) on the back; **confirm on physical samples which fields it encodes** | None |
| Layout | Standardized polycarbonate card with security features | Multiple print runs, varying fonts, field positions and photo sizes |
| Typical wear | Scratches, glare | Lamination glare, fading, yellowing, peeling |

The pipeline must classify the card type and side first, then route to the correct field template and extraction path. **The exact list of target fields per card type must be finalized from real sample cards in Week 1** (typically: Bangla name, English name, father's name, mother's name, spouse name where present, date of birth, NID number, blood group, place of birth, address, issue date).

### 1.2 Script & Linguistic Complexity
- **Mixed scripts:** Bangla and English text coexist on the card, sometimes in the same line.
- **Conjuncts (*যুক্তবর্ণ*):** ক্ষ, জ্ঞ, ন্ত, স্ট and similar ligatures break generic OCR. The recognizer needs a charset and training data that explicitly cover them.
- **Digit normalization:** Map `০১২৩৪৫৬৭৮৯` to `0123456789` before validation.
- **Address hierarchy:** Multi-line Bangla addresses (Village/Road, Post Office, Upazila/Thana, District) need line-level segmentation and structured parsing, not a single text blob.
- **Name variants:** Honorifics and spelling variants mean downstream matching must be fuzzy, not exact.

### 1.3 Real-World Capture Degradation
Lamination glare, flash reflections, perspective skew, low-light noise, motion blur, worn or faded print, and low-end phone cameras. The pipeline must be robust to these and must also reject captures beyond recovery.

### 1.4 Privacy, Security & Independence Constraints
- **Data sovereignty:** No third-party cloud LLM or OCR APIs. NID images stay on controlled infrastructure.
- **Regulatory:** Bangladesh Bank and BFIU e-KYC rules apply. Compliance must confirm data-retention rules and what verification is required downstream.
- **Licensing:** Only commercially permissive licenses (Apache-2.0, MIT, BSD) for code and pretrained weights. Avoid AGPL, and non-commercial or research-only terms.

---

## 2. End-to-End System Architecture & Approach

```
[NID Front & Back Photos]
        |
        v
 STAGE 1: Client-side quality gate (mobile app)
  - Framing guide, blur / brightness / glare checks, reject and retake
  - Decode Smart NID back barcode on-device (zxing-cpp)
        |
        v
 STAGE 2: Find & Cut  (YOLOX or RT-DETR + OpenCV)
  - Detect card corners, homography deskew to canonical size
  - Classify card type and side (Smart/Old, front/back)
  - Detect text-field boxes; portrait region detected and IGNORED
        |
        v
 STAGE 3: Read  (fine-tuned PaddleOCR + barcode cross-check)
  - Optional enhancement for low-quality crops only (A/B tested)
  - Run Bangla or English recognizer per field crop
  - Compare OCR output with barcode payload (Smart NID)
        |
        v
 STAGE 4: Clean, Validate & Format  (Python rules)
  - Bangla to ASCII digits, NID 10/13/17 checks, date parsing
  - Address parsing, field-level confidence scoring
  - Output structured JSON; low-confidence fields go to user review
        |
        v
 [Review/correction screen]  ->  [Final JSON to onboarding flow]
```

### Stage 1: Client-Side Quality Gate (Mobile App)
This stage improves final accuracy more than any server-side cleanup.
- On-screen card frame guide with auto-capture when the card fills the frame and is stable.
- **Blur:** Laplacian variance threshold. **Glare/brightness:** histogram and clipped-highlight ratio; prompt "tilt the card / move away from light".
- Guide the user to capture front and back separately and tell them which side is missing.
- **Barcode read** on the Smart NID back with `zxing-cpp` (Apache-2.0). Treat the decoded payload as untrusted input: validate its schema before use.

### Stage 2: Card Localization, Deskew and Field Detection
- Detect the card (4 corners via segmentation or detection plus contour refinement) and apply homography to a canonical size (e.g., 1012x638 px, ID-1 aspect ratio).
- Classify card type and side with the detector's class output or a small classifier.
- Detect field regions per card type. The **portrait region is detected only so it is masked/ignored**; no face processing happens in this phase.
- Detector choice: **YOLOX or RT-DETR (Apache-2.0). Do not use Ultralytics YOLOv8/YOLO11 (AGPL-3.0).**

### Stage 3: Text Recognition
- **Enhancement is optional, not default.** Bicubic upscaling adds no real information, and CLAHE or sharpening can amplify noise or break thin Bangla strokes. If the recognizer is trained on realistically degraded synthetic data, raw crops often perform as well or better. Run an A/B test on the real validation set; if enhancement helps, apply it only to crops that fail a quality check.
- Run the recognizer per field crop with the correct charset (Bangla or English by field type), returning text plus per-character confidence.
- Address fields: detect and recognize line by line, then parse in Stage 4.
- **Barcode usage:** the barcode is a **cross-check, not ground truth**. A forged card can carry a barcode that matches its printed text. A match raises confidence; a mismatch flags the record for review. Confirm which fields the barcode actually encodes before relying on it (it may not include Bangla fields).

### Stage 4: Clean, Validate & Format
- Bangla-to-ASCII digit normalization.
- NID validation: `^\d{10}$`, `^\d{13}$`, `^\d{17}$`; for 17-digit numbers, the birth-year prefix must agree with the extracted DOB.
- Date parsing with plausibility checks (not in the future, sensible age range).
- Address parser into Village/Road, Post Office, Upazila/Thana, District, with a lookup against official administrative names to correct OCR errors.
- Name normalization (whitespace, honorifics, Unicode normalization of Bangla text) and fuzzy-match utilities for downstream use.
- **Confidence thresholding:** high-confidence fields are prefilled; low-confidence fields are highlighted on a **user review/correction screen**. The NID number and DOB are critical fields: any low confidence there forces explicit user confirmation.

### Output JSON (example schema)
```json
{
  "card_type": "smart | old",
  "nid_number": {"value": "1234567890", "confidence": 0.99, "source": "ocr+barcode"},
  "name_bn": {"value": "...", "confidence": 0.94},
  "name_en": {"value": "...", "confidence": 0.97},
  "father_name": {"value": "...", "confidence": 0.92},
  "mother_name": {"value": "...", "confidence": 0.91},
  "date_of_birth": {"value": "1990-01-31", "confidence": 0.98},
  "blood_group": {"value": "O+", "confidence": 0.9},
  "address": {
    "raw": "...",
    "village_road": "...", "post_office": "...",
    "upazila_thana": "...", "district": "...",
    "confidence": 0.88
  },
  "issue_date": {"value": "...", "confidence": 0.9},
  "flags": ["barcode_mismatch", "low_confidence_address"],
  "needs_review": true
}
```

### What this extraction does not prove
OCR reads the card; it does not prove the card is genuine or that it belongs to the person holding the phone. Cross-checking against Election Commission data (through an approved route) and identity binding (such as face matching) are **deliberately out of scope for this phase**. Design the JSON and APIs so these can be added later without rework, and have Compliance confirm whether extraction-only is acceptable for the planned onboarding tier.

---

## 3. Model Selection Matrix

### 3.1 Card & Field Detection

| Rank | Model | Repo | License | Pros | Cons / When to use |
|---|---|---|---|---|---|
| **1st (recommended)** | **YOLOX (S/Nano)** | `Megvii-BaseDetection/YOLOX` | Apache-2.0 | Commercial-safe, small, fast on CPU/ONNX, easy fine-tuning for fixed-layout cards | Slightly lower accuracy than the newest YOLO variants; sufficient for a fixed-layout card |
| **2nd** | **RT-DETR / PP-YOLOE+** (PaddleDetection) | `PaddlePaddle/PaddleDetection` | Apache-2.0 | Higher accuracy ceiling; same Paddle stack as OCR | Heavier; prefer if layouts become varied or GPU serving is standard |
| **3rd (baseline)** | **OpenCV contour/homography + template matching** with a small MobileNet classifier | OpenCV | Apache-2.0 | No training, explainable, useful as fallback and for the client-side guide | Brittle under glare, clutter and worn cards |

### 3.2 Bangla/English OCR & Structured Extraction

| Rank | Model | Repo | License | Pros | Cons / When to use |
|---|---|---|---|---|---|
| **1st (recommended)** | **PaddleOCR PP-OCR recognizer (SVTR-based), fine-tuned on Bangla + English NID crops** | `PaddlePaddle/PaddleOCR` | Apache-2.0 | CPU-friendly, small, documented fine-tuning, per-character confidence, ONNX/OpenVINO export | **This is where most of the effort goes**: needs a custom Bangla character dictionary and a large synthetic text-line dataset. Confirm base-model Bangla coverage and start from the closest multilingual checkpoint |
| **2nd** | **Open-weight VLM, QLoRA fine-tuned for card-to-JSON** (e.g., Qwen2.5-VL-7B-Instruct or Qwen2-VL-2B; **verify the exact checkpoint license**) | `QwenLM/Qwen2.5-VL` | Apache-2.0 for the 7B checkpoint (verify) | One model handles layout, OCR and parsing; strong on messy captures | Needs a GPU, seconds per card, can hallucinate plausible digits, so it must be gated by Stage 4 validation. Use as a second opinion for low-confidence cases |
| **3rd (fallback)** | **EasyOCR** (Bengali + English) or **TrOCR fine-tuned on Bangla lines** | `JaidedAI/EasyOCR`, `microsoft/unilm` | Apache-2.0 / MIT (verify checkpoint) | Quick baseline | Lower accuracy on conjuncts and poor photos; benchmark and emergency fallback only |

### 3.3 Explicitly Rejected

| Model | Reason |
|---|---|
| **Ultralytics YOLOv8 / YOLO11** | AGPL-3.0: network-served use obliges source disclosure unless a paid Enterprise license is bought. Replaced by YOLOX / RT-DETR |
| **Qwen2.5-VL-3B** | Weights are under the Qwen research license, not Apache-2.0 (the 7B differs). Not for production |
| **Raw Tesseract `ben`** | License is fine, but accuracy on mobile photos with glare, skew and conjuncts is poor; throwaway baseline only |
| **Any cloud LLM/OCR API (OpenAI, Gemini, Claude, Google Vision)** | Violates data sovereignty |

*Face-recognition and liveness models (AdaFace, InsightFace, YuNet, Silent-Face-Anti-Spoofing) are removed from this phase. Revisit their weight licenses before any future face-matching work.*

---

## 4. Data Strategy & Requirements

### 4.1 Privacy-First Data Pipeline
No public dataset of real Bangladeshi NID images exists, and NIDs are sensitive PII. The strategy: **mostly synthetic data for training; small consented real sets for validation and calibration only.**

### 4.2 Dataset Breakdown

| Dataset | Purpose | Target size |
|---|---|---|
| Synthetic Smart NID front | Detector, field detection, OCR | 15,000-30,000 |
| Synthetic Smart NID back (with barcode) | Detector, barcode cross-check testing | 10,000-20,000 |
| Synthetic Old NID front (13/17-digit, multiple layouts) | Detector, OCR | 15,000-30,000 |
| Synthetic Old NID back | Detector | 5,000-10,000 |
| Synthetic Bangla/English text-line crops | OCR recognizer fine-tuning | 300,000-1,000,000 |
| Real consented NID images (employees/pilot users), **test only** | Final accuracy, threshold calibration | 500-1,000 cards across at least 15 phone models, varied lighting, new and worn cards |

If real data is later used for training, it needs explicit consent, access control, encryption and Legal sign-off, and must stay separate from the evaluation set.

### 4.3 Synthetic Generation Blueprint
1. **Templates:** Hand-recreate blank front/back templates per card type (positions, fonts, backgrounds, security patterns) from consented samples. No real personal data in templates.
2. **Text corpora:** Fake names and addresses from public Bangladeshi name lists and public administrative geocode data (division/district/upazila/union/village). Confirm each corpus license. Generate fake NID numbers in the 10/13/17-digit formats.
3. **Fonts:** Nikosh, SolaimanLipi, SutonnyMJ and OCR-B for numerals; verify each font's license. Vary size, weight, kerning, ink density.
4. **Portraits:** Synthetic or consented placeholder photos only.
5. **Degradation (Albumentations + OpenCV):** perspective warp, rotation, Gaussian/motion blur, defocus, JPEG compression, sensor noise, low-light gamma, glare overlays, lamination reflections, shadows, fading, background clutter, finger occlusion.
6. **Labels:** Bounding boxes and ground-truth text come free from the generator.
7. **Domain gap control:** Compare per-field accuracy on synthetic vs. real held-out data and improve template realism where the gap is largest.

### 4.4 Evaluation Metrics
- **Per-field exact-match accuracy** and **character error rate (CER)**.
- Suggested targets: NID number >= 99% exact match, DOB >= 98%, names and address by CER and review rate.
- **Review rate** (share of cards needing user correction) and **false-confidence rate** (wrong values with high confidence), which matters more than raw accuracy.

---

## 5. Infrastructure, Compute & GPU Requirements

### 5.1 Training Hardware (estimates)

| Task | GPU / VRAM | Approx. time | Notes |
|---|---|---|---|
| Card/field detector (YOLOX-S) | 1x 16-24 GB (RTX 4090 / A10) | 3-8 hours | ~50k images, 100-150 epochs |
| OCR recognizer fine-tuning (PaddleOCR) | 1x 24 GB | 12-36 hours | ~500k line crops; more GPUs shorten it |
| QLoRA VLM (7B, 4-bit), optional | 1x 24 GB minimum; 40-80 GB more comfortable | 12-40 hours | 2B model fits 16 GB; 20-50k synthetic card-to-JSON samples |

Storage: 1-2 TB NVMe for synthetic datasets. Train on synthetic data only in any cloud environment; keep real data on-premise.

### 5.2 Production Inference (estimates; benchmark before committing)

| | CPU-only (modular) | Single GPU (modular) | Single GPU (VLM path) |
|---|---|---|---|
| Hardware | 16 vCPU, 32 GB RAM | 8 vCPU, 32 GB RAM, 16-24 GB GPU (T4/L4/A10) | 24 GB GPU, 64 GB RAM |
| Models | YOLOX + PaddleOCR (ONNX/OpenVINO) | Same, GPU-accelerated | Quantized VLM + validation layer |
| Latency per NID (front+back) | ~0.5-1.2 s | ~0.2-0.4 s | ~3-8 s |
| Concurrency | ~5-15 NIDs/s per node | ~20-50 NIDs/s | ~1-3 NIDs/s |
| Cost | Lowest, scales out | Medium | Highest |

Recommendation: start CPU-only modular; add GPU only if throughput or accuracy requires it. Keep the VLM as an optional second opinion for low-confidence cases.

---

## 6. Phased Implementation Roadmap (6 Weeks)

| Week | Milestones |
|---|---|
| **1** | Collect consented sample cards (target 100+). **Finalize the field list per card type and confirm barcode contents.** Build synthetic generator v1. Set per-field accuracy targets. Legal review of licenses and data-handling policy |
| **2** | Generate first synthetic sets. Benchmark baselines on real samples: off-the-shelf PaddleOCR, EasyOCR and a VLM. Record per-field accuracy and error types |
| **3** | Train card/field detector. Fine-tune the OCR recognizer on Bangla/English lines. Build Stage 4 validators and address parser |
| **4** | Evaluate on the real test set. Run the enhancement A/B test. Iterate synthetic realism from failure analysis. Add barcode cross-check. Optional QLoRA VLM experiment |
| **5** | FastAPI microservices (quality check, extract), ONNX export, Docker packaging, load testing. Mobile SDK integration: camera guide, quality gate, review/correction screen |
| **6** | Security hardening, UAT on real devices, confidence-threshold calibration, Compliance sign-off, go/no-go |

Risk note: real-data collection and Compliance approvals are the likeliest delays; start both in Week 1. Removing face verification shortens the plan, but data collection, not modeling, remains the long pole.

---

## 7. Production & Security Safeguards

### 7.1 Document Integrity Checks (lightweight, can ship after v1)
- Flag screen recaptures (moire, pixel grids, abnormal banding) and photocopies (flat color, missing Smart NID security features).
- Flag tampering signals: font inconsistency across fields, edit artifacts, barcode-vs-OCR mismatch.
- These are signals for review, not proof of authenticity. Genuine verification needs the downstream checks noted in Section 2.

### 7.2 Data Protection & Operations
- **Encryption:** TLS 1.2+ in transit (certificate pinning in the app); AES-256 at rest with keys in a KMS/HSM.
- **PII minimization:** process images in memory and wipe buffers after extraction; retain images and extracted data only as long as regulation requires, with restricted and logged access.
- **Audit logging:** log every access and decision; keep raw PII out of logs.
- **Human-in-the-loop:** review queue for low-confidence fields, barcode mismatches and integrity flags; masked data by default, role-based access.
- **Model governance:** versioned models, shadow deployment before rollout, drift monitoring on per-field confidence, periodic re-benchmarking on fresh consented samples.
