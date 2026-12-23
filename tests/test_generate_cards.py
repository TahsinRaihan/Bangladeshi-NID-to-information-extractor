"""Tests for data_gen/generate_cards.py: a few made-up test cards into tmp_path (seconds, no training)."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
zxingcpp = pytest.importorskip("zxingcpp")

from data_gen import generate_cards as gc  # noqa: E402
from nid.bangla_text import normalize  # noqa: E402
from nid.fields import FIELDS_BY_ID, FIELDS_BY_NAME  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HAVE_DATA = (ROOT / "data" / "corpora" / "raw" / "geocode" / "upazilas.csv").exists() and \
    any((ROOT / "data_gen" / "fonts").glob("Arimo*"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="corpora/fonts not downloaded (Steps 3-4)")


@pytest.fixture(scope="module")
def templates():
    return gc.load_templates(gc.TEMPLATES_DIR, test_cards=True)


@pytest.fixture(scope="module")
def fonts():
    return gc.load_fonts() if HAVE_DATA else None


def test_test_layouts_load_and_are_test_only(templates):
    assert {t.variant for t in templates} == {"test_front", "test_back"}
    assert all(t.test_only and t.image is None for t in templates)


def test_real_mode_never_uses_test_layouts():
    # the repo has only test layouts: real mode must refuse instead of silently using them
    with pytest.raises(FileNotFoundError, match="--test-cards"):
        gc.load_templates(gc.TEMPLATES_DIR, test_cards=False)


def test_unknown_field_is_rejected(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({
        "variant": "x", "card_class": "smart_front", "test_only": True, "size": [1600, 1009],
        "fields": {"made_up": {"box": [0, 0, 10, 10]}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="made_up"):
        gc.load_templates(tmp_path, test_cards=True)


def test_yolo_label_lines():
    assert gc.yolo_box(3, [0, 0, 800, 504.5], 1600, 1009) == "3 0.250000 0.250000 0.500000 0.500000"
    corners = np.array([[10, 20], [110, 20], [110, 70], [10, 70]], np.float32)
    parts = gc.yolo_pose(1, corners, 200, 100).split()
    assert len(parts) == 5 + 4 * 3 and parts[0] == "1"
    assert parts[5:8] == ["0.050000", "0.200000", "2"]  # corner 0 first


@needs_data
def test_card_is_repeatable_and_truth_matches(templates, fonts):
    front = next(t for t in templates if t.variant == "test_front")
    a = gc.make_card(front, fonts, random.Random(5), np.random.default_rng(5))
    b = gc.make_card(front, fonts, random.Random(5), np.random.default_rng(5))
    assert np.array_equal(a.flat, b.flat)
    assert a.flat.shape == (1009, 1600, 3)
    for name in ("name_bn", "name_en", "father_bn", "mother_bn", "dob", "nid_no", "portrait"):
        assert name in a.fields, name
    for name, f in a.fields.items():
        x1, y1, x2, y2 = f["box"]
        assert 0 <= x1 < x2 < 1600 and 0 <= y1 < y2 < 1009
        if FIELDS_BY_NAME[name].reader.value == "bn":
            assert f["text"] and normalize(f["text"]) == f["text"]


@needs_data
def test_back_barcode_decodes(templates, fonts):
    back = next(t for t in templates if t.variant == "test_back")
    s = gc.make_card(back, fonts, random.Random(1), np.random.default_rng(1))
    x1, y1, x2, y2 = s.fields["barcode"]["box"]
    found = zxingcpp.read_barcodes(np.ascontiguousarray(s.flat[y1:y2 + 1, x1:x2 + 1]))
    assert found and found[0].text == s.fields["barcode"]["text"]
    assert len(s.fields["address_bn"]["lines"]) >= 1


@needs_data
def test_generate_writes_yolo_datasets(tmp_path, templates, fonts):
    n = gc.generate(tmp_path, templates, per_class=1, val_per_class=0, seed=0, fonts=fonts)
    assert n == 2  # one front + one back
    for sub, kpts in [("yolo_fields", False), ("yolo_card", True)]:
        images = sorted((tmp_path / sub / "images" / "train").glob("*.jpg"))
        assert len(images) == 2
        assert (tmp_path / sub / "data.yaml").is_file()
        for img in images:
            rows = (tmp_path / sub / "labels" / "train" / f"{img.stem}.txt").read_text().split("\n")[:-1]
            assert rows
            for row in rows:
                values = row.split()
                assert len(values) == (17 if kpts else 5)
                if not kpts:
                    assert int(values[0]) in FIELDS_BY_ID
                assert all(0.0 <= float(v) <= 1.0 for v in values[1:5])
    truth = json.loads(next((tmp_path / "cards" / "train").glob("*.json")).read_text(encoding="utf-8"))
    assert truth["test_only"] is True and len(truth["corners"]) == 4
