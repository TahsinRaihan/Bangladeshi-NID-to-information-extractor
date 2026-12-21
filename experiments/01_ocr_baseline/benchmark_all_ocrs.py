import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import time
import cv2
import easyocr
import pytesseract
from paddleocr import PaddleOCR
from rapidocr import RapidOCR

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

IMAGES = ["../../data/samples/nid_sample.jpg", "../../data/samples/NID_(Back).jpg"]  # real samples, gitignored
OUTPUT_FILE = "../../data/samples/ocr_benchmark_report.txt"  # contains personal data, gitignored
lines_out = []

def log(line=""):
    print(line)
    lines_out.append(line)

easy = easyocr.Reader(["bn", "en"], gpu=False)
paddle = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    device="cpu",
    enable_mkldnn=False,
)
rapid = RapidOCR()

engines = [
    ("EasyOCR (bn+en)", lambda p: [(t, s) for _, t, s in easy.readtext(p)]),
    ("PaddleOCR (en)", lambda p: list(zip(
        (r := paddle.predict(p))[0].get("rec_texts", []),
        r[0].get("rec_scores", []),
    ))),
    ("RapidOCR (onnx)", lambda p: list(zip(
        (r := rapid(p)).txts or [],
        r.scores or [],
    ))),
    ("Tesseract (ben+eng)", lambda p: [
        (ln.strip(), None)
        for ln in pytesseract.image_to_string(
            cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB),
            lang="ben+eng",
            config="--psm 6",
        ).splitlines()
        if ln.strip()
    ]),
]

for name, run_fn in engines:
    log(f"=== {name} ===")
    for img in IMAGES:
        t0 = time.time()
        preds = run_fn(img)
        dt = time.time() - t0
        log(f"[{img}] ({dt:.2f}s)")
        for text, score in preds:
            log(f"  {f'[{score:.2f}] ' if score is not None else ''}{text}")
        log()

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(lines_out))