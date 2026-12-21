import time
import easyocr

IMAGES = ["nid_sample.jpg", "NID_(Back).jpg"]
reader = easyocr.Reader(["bn", "en"], gpu=False)

for img_path in IMAGES:
    start = time.time()
    results = reader.readtext(img_path)
    elapsed = time.time() - start

    print(f"\n=== EasyOCR: {img_path} ({elapsed:.2f}s) ===")
    for bbox, text, conf in results:
        print(f"[{conf:.2f}] {text}")