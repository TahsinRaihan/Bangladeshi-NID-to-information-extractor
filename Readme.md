# Bangla NID Extractor

An end-to-end computer vision and OCR pipeline for extracting structured JSON data from Bangladeshi National ID cards, supporting both Smart NID and Old Laminated NID formats.

## Overview

This project takes front and back photos of a Bangladeshi NID card, corrects tilt and lighting issues, locates each text field, reads Bangla and English characters, and returns clean JSON output with confidence scores.

## How It Works

1. **Card Detection and Deskewing**
   Detects the outer corners of the NID card in a phone photo and applies OpenCV perspective transformation to produce a flat, straight image.

2. **Field Localization**
   Uses an object detection model (RT-DETR or YOLOv8) to crop individual text regions while ignoring the portrait photo.
   - Front fields: `name_bn`, `name_en`, `father_bn`, `mother_bn`, `dob`, `nid_no`
   - Back fields: `address_bn`, `blood_group`, `issue_date`

3. **Image Enhancement and Text Recognition**
   - Decodes the PDF417 barcode on the back of Smart NIDs using `zxing-cpp` for exact English fields.
   - Enhances blurry or low-light text crops using bicubic upscaling, CLAHE contrast adjustment, and bilateral filtering.
   - Reads Bangla and English text strips using a custom Bangla-trained PaddleOCR recognition model.

4. **Post-Processing and JSON Output**
   Converts Bangla digits to standard English digits, validates 10, 13, and 17-digit NID formats, and returns structured JSON.

## Project Structure

```text
bangla-nid-extractor/
├── data_gen/
│   ├── generate_cards.py
│   └── generate_ocr_strips.py
├── phase1_detector/
│   ├── deskew.py
│   └── train_detector.py
├── phase2_ocr/
│   ├── barcode_reader.py
│   ├── enhance.py
│   └── ben_dict.txt
├── phase3_api/
│   ├── main.py
│   └── postprocess.py
├── requirements.txt
└── README.md