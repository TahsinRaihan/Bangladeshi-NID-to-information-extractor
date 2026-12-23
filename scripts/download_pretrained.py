"""Download the pretrained starting models ONCE and pin them (Execution Plan Step 3).

Everything lands in models/pretrained/<name>/ (gitignored, back it up).
Every file is checked against PINNED_SHA256 (the run stops on a mismatch); already-downloaded
files are checked too, so re-running it is the way to verify a copy (e.g. on the GPU PC).
Production must never download models at runtime.

  Name                              Env         Used for
  yolov8s-pose                      env-yolo    card + 4 corners (Step 14)
  yolov8s                           env-yolo    field boxes (Step 15)
  en_PP-OCRv5_mobile_rec_onnx       any         English fields, used as is (Step 17); official ONNX
  PP-OCRv5_mobile_det_onnx          any         address line split (Step 22); official ONNX
  devanagari_PP-OCRv5_mobile_rec    env-paddle  Bangla recognizer starting weights (Bangla plan Step 2)
                                                TRAINING weights (.pdparams), not the inference model
  PP-OCRv5_mobile_rec (--fallback)  env-paddle  backup starting weights if Devanagari does badly

Only the standard library is used, so it runs in either env.

Usage:
  python scripts/download_pretrained.py yolo
  python scripts/download_pretrained.py paddle [--fallback]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRETRAINED_DIR = REPO_ROOT / "models" / "pretrained"

_ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download/v8.3.0"
_PADDLE_TRAIN = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model"
_PADDLE_INFER = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0"

# name -> download URL. A .tar is unpacked into <out>/<name>/; any other file is saved there as is.
YOLO_MODELS = {
    "yolov8s-pose": f"{_ULTRALYTICS}/yolov8s-pose.pt",
    "yolov8s": f"{_ULTRALYTICS}/yolov8s.pt",
}
PADDLE_MODELS = {
    "devanagari_PP-OCRv5_mobile_rec": f"{_PADDLE_TRAIN}/devanagari_PP-OCRv5_mobile_rec_pretrained.pdparams",
    "en_PP-OCRv5_mobile_rec_onnx": f"{_PADDLE_INFER}/en_PP-OCRv5_mobile_rec_onnx_infer.tar",
    "PP-OCRv5_mobile_det_onnx": f"{_PADDLE_INFER}/PP-OCRv5_mobile_det_onnx_infer.tar",
}
PADDLE_FALLBACK = {
    "PP-OCRv5_mobile_rec": f"{_PADDLE_TRAIN}/PP-OCRv5_mobile_rec_pretrained.pdparams",
}

# Full sha256 of the files we trained and tested with (path relative to models/pretrained/).
# fetch() stops on any mismatch, so a changed upstream file can never slip in unnoticed.
# The fallback model was never downloaded: pin it here the first time it is.
PINNED_SHA256 = {
    "yolov8s-pose/yolov8s-pose.pt": "234314cd8baf62616791aceb9ea6ad5c19f26cf6c0d8f3a1bfce1e23b186cfb3",
    "yolov8s/yolov8s.pt": "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a",
    "devanagari_PP-OCRv5_mobile_rec/devanagari_PP-OCRv5_mobile_rec_pretrained.pdparams":
        "5bd72af493e097f835ab13c70ae5168f75ff0504a432cc4313dfec5f22a57a83",
    "en_PP-OCRv5_mobile_rec_onnx/en_PP-OCRv5_mobile_rec_onnx_infer/inference.onnx":
        "b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f",
    "en_PP-OCRv5_mobile_rec_onnx/en_PP-OCRv5_mobile_rec_onnx_infer/inference.yml":
        "27e91d0582f40168aa218303c76e184bc78fa7a5d105aad0cfbad8458b441067",
    "PP-OCRv5_mobile_det_onnx/PP-OCRv5_mobile_det_onnx_infer/inference.onnx":
        "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
    "PP-OCRv5_mobile_det_onnx/PP-OCRv5_mobile_det_onnx_infer/inference.yml":
        "98069072e1b6b37d727fd9d9f11725faa46d6ea0de012f2ed26caea011c37699",
}


def verify(files: list[Path], out_dir: Path) -> None:
    """Stop if a pinned file's sha256 differs. Unpinned files are only reported."""
    bad = []
    for p in files:
        rel = p.relative_to(out_dir).as_posix()
        got = sha256(p)
        want = PINNED_SHA256.get(rel)
        status = "ok" if got == want else ("NOT PINNED" if want is None else "MISMATCH")
        print(f"       {rel}  {p.stat().st_size:,} bytes  sha256 {got}  [{status}]")
        if want is not None and got != want:
            bad.append(rel)
    if bad:
        raise SystemExit(f"sha256 mismatch (do not use these files): {', '.join(bad)}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, url: str, out_dir: Path) -> list[Path]:
    """Download url into out_dir/name/ (unpacking a .tar). Skip if already there. Return the files."""
    target = out_dir / name
    if target.is_dir() and any(target.iterdir()):
        print(f"[skip] {name}: already in {target}")
    else:
        target.mkdir(parents=True, exist_ok=True)
        filename = url.rsplit("/", 1)[-1]
        print(f"[get ] {name}: {url}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_file = Path(tmp) / filename
            with urllib.request.urlopen(url, timeout=60) as resp, tmp_file.open("wb") as f:
                shutil.copyfileobj(resp, f)
            if filename.endswith(".tar"):
                with tarfile.open(tmp_file) as tar:
                    tar.extractall(target, filter="data")  # "data" blocks paths outside target
            else:
                shutil.move(str(tmp_file), target / filename)
    # skip hidden leftovers some archives carry (e.g. .cache/huggingface, .gitattributes)
    files = sorted(p for p in target.rglob("*")
                   if p.is_file() and not any(part.startswith(".") for part in p.relative_to(target).parts))
    verify(files, out_dir)
    return files


def download_yolo(out_dir: Path) -> None:
    """Fetch the Ultralytics weights into out_dir/<name>/ and print their sha256."""
    for name, url in YOLO_MODELS.items():
        fetch(name, url, out_dir)


def download_paddle(out_dir: Path, fallback: bool = False) -> None:
    """Fetch the PaddleOCR models into out_dir/<name>/ and print their sha256."""
    models = {**PADDLE_MODELS, **(PADDLE_FALLBACK if fallback else {})}
    for name, url in models.items():
        fetch(name, url, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", choices=["yolo", "paddle"])
    parser.add_argument("--out", type=Path, default=PRETRAINED_DIR)
    parser.add_argument("--fallback", action="store_true", help="also get PP-OCRv5_mobile_rec (134 MB)")
    args = parser.parse_args()
    if args.group == "yolo":
        download_yolo(args.out)
    else:
        download_paddle(args.out, args.fallback)


if __name__ == "__main__":
    main()
