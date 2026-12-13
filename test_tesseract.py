import time
import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

IMAGES = ["nid_sample.jpg", "NID_(Back).jpg"]

for img_path in IMAGES:
    img = cv2.imread(img_path)
    # Convert BGR to RGB for Tesseract
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    start = time.time()
    text = pytesseract.image_to_string(rgb, lang="ben+eng", config="--psm 6")
    elapsed = time.time() - start

    print(f"\n=== Tesseract (ben+eng): {img_path} ({elapsed:.2f}s) ===")
    print(text.strip())
