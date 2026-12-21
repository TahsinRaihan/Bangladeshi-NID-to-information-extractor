import time
from rapidocr import RapidOCR

IMAGES = ["nid_sample.jpg", "NID_(Back).jpg"]
engine = RapidOCR()

for img_path in IMAGES:
    start = time.time()
    result = engine(img_path)
    elapsed = time.time() - start

    print(f"\n=== RapidOCR: {img_path} ({elapsed:.2f}s) ===")
    if result.txts:
        for text, score in zip(result.txts, result.scores):
            print(f"[{score:.2f}] {text}")
