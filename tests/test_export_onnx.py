"""Tests for the model-free helpers in training/export_onnx.py (no export, no models loaded)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("export_onnx", ROOT / "training" / "export_onnx.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)


def test_rec_input_keeps_aspect_and_pads():
    img = np.full((24, 100, 3), 255, np.uint8)  # 48 / 24 = x2 -> width 200
    x = ex.rec_input(img)
    assert x.shape == (1, 3, 48, 640) and x.dtype == np.float32
    assert np.allclose(x[..., :200], 1.0) and np.allclose(x[..., 200:], 0.0)
    long = ex.rec_input(np.zeros((10, 5000, 3), np.uint8))
    assert np.allclose(long, -1.0)  # capped at 640, fully used


class _T:  # stands in for a torch tensor
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def test_yolo_rows_sort_makes_order_irrelevant():
    def result(order):
        cls = [[1, 0][i] for i in order]
        xyxy = [[[50, 5, 60, 9], [10, 5, 20, 9]][i] for i in order]
        return SimpleNamespace(boxes=SimpleNamespace(cls=_T(cls), xyxy=_T(xyxy)), keypoints=None)
    assert np.array_equal(ex._yolo_rows(result([0, 1])), ex._yolo_rows(result([1, 0])))
    assert ex._yolo_rows(result([0, 1]))[0, 0] == 0  # class 0 first


def test_install_official_writes_model_and_dictionary(tmp_path, monkeypatch):
    src = tmp_path / "pre" / "en_PP-OCRv5_mobile_rec_onnx" / "en_infer"
    src.mkdir(parents=True)
    (src / "inference.onnx").write_bytes(b"onnx")
    (src / "inference.yml").write_text(yaml.safe_dump({"PostProcess": {"name": "CTCLabelDecode",
                                                                       "character_dict": ["0", "1", "A"]}}))
    monkeypatch.setattr(ex, "OFFICIAL_ONNX", {"en_rec": ("en_PP-OCRv5_mobile_rec_onnx", tmp_path / "m" / "en_rec.onnx")})
    monkeypatch.setattr(ex, "EN_DICT", tmp_path / "m" / "en_dict.txt")
    written = ex.install_official("en_rec", pretrained=tmp_path / "pre")
    assert [p.name for p in written] == ["en_rec.onnx", "en_dict.txt"]
    assert (tmp_path / "m" / "en_dict.txt").read_text(encoding="utf-8") == "0\n1\nA\n"


def test_install_official_needs_the_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_pretrained"):
        ex.install_official("text_det", pretrained=tmp_path)


def _cfg(path: Path, dict_rel: str) -> Path:
    path.write_text(yaml.safe_dump({"Global": {"character_dict_path": dict_rel}}), encoding="utf-8")
    return path


def test_dict_check_passes_and_returns_the_config_dictionary(tmp_path):
    ckpt = tmp_path / "bn_rec_visual"
    ckpt.mkdir()
    _cfg(ckpt / "config.yml", "./data_gen/ben_dict_visual.txt")
    cfg = _cfg(tmp_path / "bn_rec_visual.yml", "data_gen/ben_dict_visual.txt")
    got = ex.check_dict_matches_checkpoint(str(cfg), str(ckpt / "best_accuracy"))
    assert got == (ROOT / "data_gen" / "ben_dict_visual.txt").resolve()


def test_dict_check_stops_on_a_unicode_config_for_a_visual_checkpoint(tmp_path):
    ckpt = tmp_path / "bn_rec_visual"
    ckpt.mkdir()
    _cfg(ckpt / "config.yml", "./data_gen/ben_dict_visual.txt")
    cfg = _cfg(tmp_path / "bn_rec.yml", "./data_gen/ben_dict.txt")
    with pytest.raises(SystemExit, match="dictionary mismatch"):
        ex.check_dict_matches_checkpoint(str(cfg), str(ckpt / "best_accuracy"))
