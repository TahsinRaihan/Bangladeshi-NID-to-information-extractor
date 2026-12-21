import time
import easyocr

IMAGES = ["../../data/samples/nid_sample.jpg", "../../data/samples/NID_(Back).jpg"]  # real samples, gitignored
reader = easyocr.Reader(["bn", "en"], gpu=False)

for img_path in IMAGES:
    start = time.time()
    results = reader.readtext(img_path)
    elapsed = time.time() - start

    print(f"\n=== EasyOCR: {img_path} ({elapsed:.2f}s) ===")
    for bbox, text, conf in results:
        print(f"[{conf:.2f}] {text}")