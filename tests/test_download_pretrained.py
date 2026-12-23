"""Tests for scripts/download_pretrained.py using local file:// URLs (no internet)."""

import importlib.util
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("download_pretrained", ROOT / "scripts" / "download_pretrained.py")
dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dp)


def test_plain_file_is_saved_and_skipped_next_time(tmp_path):
    src = tmp_path / "weights.pdparams"
    src.write_bytes(b"abc")
    out = tmp_path / "out"
    files = dp.fetch("m", src.as_uri(), out)
    assert [f.name for f in files] == ["weights.pdparams"]
    assert dp.sha256(files[0]) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    src.write_bytes(b"changed")
    assert dp.fetch("m", src.as_uri(), out)[0].read_bytes() == b"abc"  # already there: not downloaded again


def test_tar_is_unpacked(tmp_path):
    src = tmp_path / "model_infer.tar"
    with tarfile.open(src, "w") as tar:
        data = b"onnx-bytes"
        info = tarfile.TarInfo("model_infer/inference.onnx")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    files = dp.fetch("m", src.as_uri(), tmp_path / "out")
    assert [f.relative_to(tmp_path / "out").as_posix() for f in files] == ["m/model_infer/inference.onnx"]


def test_model_lists_point_to_pinned_names():
    assert "devanagari_PP-OCRv5_mobile_rec" in dp.PADDLE_MODELS
    assert all(url.startswith("https://") for url in {**dp.YOLO_MODELS, **dp.PADDLE_MODELS}.values())


def test_pinned_file_with_wrong_hash_stops(tmp_path, monkeypatch):
    src = tmp_path / "weights.pdparams"
    src.write_bytes(b"abc")
    monkeypatch.setitem(dp.PINNED_SHA256, "m/weights.pdparams", "0" * 64)
    try:
        dp.fetch("m", src.as_uri(), tmp_path / "out")
    except SystemExit as e:
        assert "m/weights.pdparams" in str(e)
    else:
        raise AssertionError("mismatch did not stop")


def test_every_main_model_has_a_pinned_hash():
    pinned_dirs = {k.split("/", 1)[0] for k in dp.PINNED_SHA256}
    assert set(dp.YOLO_MODELS) | set(dp.PADDLE_MODELS) <= pinned_dirs
    assert all(len(h) == 64 for h in dp.PINNED_SHA256.values())
