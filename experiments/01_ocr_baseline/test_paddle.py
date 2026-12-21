import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"

import time
from paddleocr import PaddleOCR

IMAGES = ["../../data/samples/nid_sample.jpg", "../../data/samples/NID_(Back).jpg"]  # real samples, gitignored

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    device="cpu",
    enable_mkldnn=False,
)

for img_path in IMAGES:
    start = time.time()
    result = ocr.predict(img_path)
    elapsed = time.time() - start

    print(f"\n=== PaddleOCR (lang='en'): {img_path} ({elapsed:.2f}s) ===")
    for res in result:
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])
        for text, score in zip(texts, scores):
            print(f"[{score:.2f}] {text}")