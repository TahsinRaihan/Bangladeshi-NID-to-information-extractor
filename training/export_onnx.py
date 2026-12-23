"""Export all models to ONNX and check parity (Execution Plan Step 18).

  card, fields   YOLOv8 .pt -> ONNX (opset 17) with Ultralytics                       (env-yolo)
  bn_rec         PaddleOCR tools/export_model.py -> inference model -> paddle2onnx    (env-paddle)
                 NOTE: paddle2onnx 2.1.0 does not load with paddle 3.3.1 on Windows (see
                 requirements/env-paddle.txt). Run bn_rec export on Linux or in an export env.
  en_rec, text_det  PaddleOCR publishes these as ONNX already: "install" just copies them
                 (and writes en_dict.txt) to the paths in configs/pipeline.yaml. No conversion.

Parity check on 500 real val images: boxes within 1 px, text identical >= 99.9%.
  YOLO:    the .pt and the .onnx predict on the same images; same classes, boxes/corners <= 1 px.
  bn_rec:  Paddle inference and onnxruntime get the same line crops; the best class per time
           step (= the decoded text) must be identical.

Usage:
  python training/export_onnx.py card   --weights runs/card_pose/card_pose_v1/weights/best.pt --samples <val images>
  python training/export_onnx.py fields --weights runs/fields/fields_v1/weights/best.pt --samples <val images>
  python training/export_onnx.py bn_rec --config configs/bn_rec.yml --weights output/bn_rec_ft/best_accuracy --samples <val line crops>
      (LABELS=visual: --config configs/bn_rec_visual.yml --weights output/bn_rec_ft_visual/best_accuracy)
      --config is required: the dictionary copied next to the ONNX model must be the one the
      checkpoint was trained with. The script also checks the config.yml PaddleOCR saved beside it.
  python training/export_onnx.py en_rec        # copy the official ONNX + write models/en_dict.txt
  python training/export_onnx.py text_det      # copy the official ONNX
"""

from __future__ import annotations

import argparse
import glob
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS = REPO_ROOT / "models"
PRETRAINED = MODELS / "pretrained"
PADDLEOCR = REPO_ROOT / "third_party" / "PaddleOCR"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

YOLO_TARGETS = {  # model -> (imgsz, output file); paths match configs/pipeline.yaml
    "card": (640, MODELS / "card_pose_v1.onnx"),
    "fields": (1024, MODELS / "fields_v1.onnx"),
}
OFFICIAL_ONNX = {  # model -> (downloaded folder, output file)
    "en_rec": ("en_PP-OCRv5_mobile_rec_onnx", MODELS / "en_rec.onnx"),
    "text_det": ("PP-OCRv5_mobile_det_onnx", MODELS / "text_det.onnx"),
}
EN_DICT = MODELS / "en_dict.txt"
BN_ONNX = MODELS / "bn_rec_v1.onnx"
BN_DICT = MODELS / "bn_rec_v1" / "ben_dict.txt"
PADDLE_OPSET = 14
REC_HEIGHT, REC_MAX_WIDTH = 48, 640


# ---------------------------------------------------------------- export


def export_yolo(weights: str, imgsz: int, out: str) -> Path:
    """YOLOv8 .pt -> ONNX at a FIXED input size (the pipeline letterboxes to it)."""
    from ultralytics import YOLO

    made = Path(YOLO(weights).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(made, out)
    return out


def _inference_files(model_dir: Path) -> tuple[Path, Path]:
    """(model file, params file) of a Paddle inference model: inference.json (PIR) or .pdmodel."""
    params = model_dir / "inference.pdiparams"
    for name in ("inference.json", "inference.pdmodel"):
        if (model_dir / name).is_file() and params.is_file():
            return model_dir / name, params
    raise FileNotFoundError(f"no Paddle inference model in {model_dir}")


def check_dict_matches_checkpoint(config: str, weights: str) -> Path:
    """Return the config's dictionary; stop if the checkpoint was trained with a different one.

    PaddleOCR writes config.yml into save_model_dir next to best_accuracy.pdparams. If it is there,
    its character_dict_path must match --config's (Unicode vs visual dictionaries differ by 3
    characters, and the wrong one would silently mis-decode every line)."""
    import yaml

    def dict_of(cfg: Path) -> Path:
        rel = yaml.safe_load(cfg.read_text(encoding="utf-8"))["Global"]["character_dict_path"]
        return (REPO_ROOT / rel).resolve()

    wanted = dict_of(Path(config))
    saved_cfg = Path(weights).parent / "config.yml"
    if saved_cfg.exists():
        trained = dict_of(saved_cfg)
        if trained != wanted:
            sys.exit(f"dictionary mismatch: {config} uses {wanted.name} but the checkpoint was trained "
                     f"with {trained.name} ({saved_cfg}). Pass the matching --config.")
    else:
        print(f"warning: no {saved_cfg}; cannot confirm the checkpoint's dictionary")
    return wanted


def export_paddle(config: str, weights: str, out_dir: str, onnx_path: str) -> Path:
    """Training checkpoint -> Paddle inference model (out_dir) -> ONNX (onnx_path)."""
    out_dir = Path(out_dir)
    subprocess.run([sys.executable, str(PADDLEOCR / "tools" / "export_model.py"), "-c", config, "-o",
                    f"Global.pretrained_model={weights}", f"Global.save_inference_dir={out_dir}"],
                   check=True, cwd=REPO_ROOT)
    model_file, params_file = _inference_files(out_dir)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["paddle2onnx", "--model_dir", str(out_dir), "--model_filename", model_file.name,
                    "--params_filename", params_file.name, "--save_file", str(onnx_path),
                    "--opset_version", str(PADDLE_OPSET)], check=True)
    return onnx_path


def install_official(name: str, pretrained: Path = PRETRAINED) -> list[Path]:
    """Copy an official PaddleOCR ONNX model to its pipeline path (en_rec also gets en_dict.txt)."""
    import yaml

    folder, target = OFFICIAL_ONNX[name]
    found = glob.glob(str(pretrained / folder / "*" / "inference.onnx"))
    if len(found) != 1:
        raise FileNotFoundError(f"{folder} not downloaded (python scripts/download_pretrained.py paddle)")
    src = Path(found[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    written = [target]
    if name == "en_rec":
        # Output classes = blank + these characters + space (use_space_char), so the file holds
        # only the characters, one per line, same convention as ben_dict.txt.
        info = yaml.safe_load((src.parent / "inference.yml").read_text(encoding="utf-8"))
        chars = info["PostProcess"]["character_dict"]
        EN_DICT.write_text("".join(f"{c}\n" for c in chars), encoding="utf-8", newline="\n")
        written.append(EN_DICT)
    return written


# ---------------------------------------------------------------- parity


def _sample_images(samples: str, limit: int) -> list[Path]:
    paths = sorted(p for p in Path(samples).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise FileNotFoundError(f"no images in {samples}")
    return paths[:limit]


def _yolo_rows(result) -> np.ndarray:
    """One row per detection: class, x1, y1, x2, y2 (+ keypoint x, y ...), sorted for matching."""
    boxes = result.boxes
    rows = np.concatenate([boxes.cls.cpu().numpy()[:, None], boxes.xyxy.cpu().numpy()], axis=1)
    if result.keypoints is not None and len(rows):
        rows = np.concatenate([rows, result.keypoints.xy.cpu().numpy().reshape(len(rows), -1)], axis=1)
    return rows[np.lexsort(rows[:, 2::-1].T)] if len(rows) else rows


def parity_yolo(original: str, onnx_path: str, samples: str, imgsz: int, limit: int = 500,
                max_px: float = 1.0) -> dict:
    from ultralytics import YOLO

    pt, ox = YOLO(original), YOLO(onnx_path)
    same, worst, count_mismatch = 0, 0.0, 0
    images = _sample_images(samples, limit)
    # Both on CPU, and the .pt model gets the SAME square letterbox as the fixed-size ONNX model
    # (rect=False). Otherwise Ultralytics pads the .pt input to the smallest stride multiple and the
    # two models see different pixels, which looks like a parity failure but is not an export bug.
    opts = dict(imgsz=imgsz, device="cpu", verbose=False)
    for path in images:
        a = _yolo_rows(pt.predict(str(path), rect=False, **opts)[0])
        b = _yolo_rows(ox.predict(str(path), **opts)[0])
        if a.shape == b.shape and np.array_equal(a[:, 0], b[:, 0]):
            diff = float(np.abs(a[:, 1:] - b[:, 1:]).max()) if len(a) else 0.0
            worst = max(worst, diff)
            same += diff <= max_px
        else:  # a borderline box kept by one model only (common for a 1-epoch smoke model)
            count_mismatch += 1
    return {"images": len(images), "same": same, "share": same / len(images), "worst_px": worst,
            "detection_count_or_class_mismatch": count_mismatch}


def rec_input(img: np.ndarray, height: int = REC_HEIGHT, max_width: int = REC_MAX_WIDTH) -> np.ndarray:
    """BGR/RGB uint8 line crop -> 1 x 3 x 48 x W float32, as PaddleOCR's RecResizeImg does."""
    import cv2

    h, w = img.shape[:2]
    new_w = min(max_width, max(1, int(np.ceil(height * w / h))))
    x = cv2.resize(img, (new_w, height)).astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    out = np.zeros((1, 3, height, max_width), np.float32)
    out[0, :, :, :new_w] = x.transpose(2, 0, 1)
    return out


def parity_paddle_rec(model_dir: str, onnx_path: str, samples: str, limit: int = 500) -> dict:
    """Same input to Paddle inference and onnxruntime; compare the best class per time step."""
    import cv2
    import onnxruntime as ort
    from paddle import inference

    model_file, params_file = _inference_files(Path(model_dir))
    cfg = inference.Config(str(model_file), str(params_file))
    cfg.disable_gpu()
    predictor = inference.create_predictor(cfg)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    same, worst = 0, 0.0
    images = _sample_images(samples, limit)
    for path in images:
        x = rec_input(cv2.imread(str(path)))
        handle = predictor.get_input_handle(predictor.get_input_names()[0])
        handle.reshape(x.shape)
        handle.copy_from_cpu(x)
        predictor.run()
        a = predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()
        b = session.run(None, {session.get_inputs()[0].name: x})[0]
        worst = max(worst, float(np.abs(a - b).max()))
        same += bool(np.array_equal(a.argmax(-1), b.argmax(-1)))
    return {"images": len(images), "same": same, "share": same / len(images), "max_abs_diff": worst}


def parity_check(original: str, onnx_path: str, samples: str, *, model: str = "card", limit: int = 500) -> dict:
    if model in YOLO_TARGETS:
        return parity_yolo(original, onnx_path, samples, YOLO_TARGETS[model][0], limit)
    return parity_paddle_rec(original, onnx_path, samples, limit)


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=["card", "fields", "bn_rec", "en_rec", "text_det"])
    parser.add_argument("--weights", help="card/fields: best.pt; bn_rec: checkpoint prefix (no .pdparams)")
    parser.add_argument("--config", help="bn_rec only, required: configs/bn_rec.yml or configs/bn_rec_visual.yml")
    parser.add_argument("--samples", help="folder of REAL val images (card/fields) or line crops (bn_rec)")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--min-share", type=float, default=0.999, help="parity pass mark")
    args = parser.parse_args()

    if args.model in OFFICIAL_ONNX:
        for p in install_official(args.model):
            print(f"wrote {p}")
        return
    if not args.weights:
        parser.error(f"{args.model} needs --weights")
    if args.model == "bn_rec" and not args.config:
        parser.error("bn_rec needs --config (configs/bn_rec.yml or configs/bn_rec_visual.yml)")

    if args.model in YOLO_TARGETS:
        imgsz, out = YOLO_TARGETS[args.model]
        onnx_path = export_yolo(args.weights, imgsz, str(out))
        original = args.weights
    else:
        dict_path = check_dict_matches_checkpoint(args.config, args.weights)
        inference_dir = MODELS / "bn_rec_v1" / "inference"
        onnx_path = export_paddle(args.config, args.weights, str(inference_dir), str(BN_ONNX))
        BN_DICT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dict_path, BN_DICT)  # the ONNX model is useless without ITS dictionary
        original = str(inference_dir)
    print(f"wrote {onnx_path}")

    if args.samples:
        report = parity_check(original, str(onnx_path), args.samples, model=args.model, limit=args.limit)
        print(report)
        if report["share"] < args.min_share:
            sys.exit(f"PARITY FAILED: {report['share']:.4f} < {args.min_share}")
    else:
        print("no --samples: parity NOT checked (required before release)")


if __name__ == "__main__":
    main()
