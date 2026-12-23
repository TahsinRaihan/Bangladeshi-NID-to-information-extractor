"""Tests for training/make_bn_rec_config.py. Small made-up configs; no training."""

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("make_bn_rec_config", ROOT / "training" / "make_bn_rec_config.py")
mk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mk)

STOCK = ROOT / mk.STOCK
OVERRIDES = ROOT / mk.OVERRIDES


def _tiny_stock() -> dict:
    """The parts of the real stock layout that the script touches."""
    return {
        "Global": {"max_text_length": 25, "use_space_char": True, "checkpoints": None,
                   "pretrained_model": None, "character_dict_path": "x.txt",
                   "d2s_train_image_shape": [3, 48, 320]},
        "Architecture": {"Head": {"head_list": [{"CTCHead": {"Head": {}}},
                                                {"NRTRHead": {"nrtr_dim": 384, "max_text_length": 25}}]}},
        "Metric": {"name": "RecMetric", "ignore_space": False},
        "Train": {"dataset": {"transforms": [{"DecodeImage": {}},
                                             {"RecConAug": {"image_shape": [48, 320, 3], "max_text_length": 25}},
                                             {"RecAug": None}]},
                  "sampler": {"scales": [[320, 32], [320, 48]], "first_bs": 128}},
        "Eval": {"dataset": {"transforms": [{"RecResizeImg": {"image_shape": [3, 48, 320]}}]}},
    }


def _tiny_overrides() -> dict:
    return {
        "Global": {"max_text_length": 70, "d2s_train_image_shape": [3, 48, 640]},
        "Train": {"sampler": {"scales": [[640, 32], [640, 48]]}},
        "_list_overrides": {"nrtr_max_text_length": 70, "train_concat_max_text_length": 70,
                            "train_concat_image_shape": [48, 640, 3], "eval_image_shape": [3, 48, 640]},
    }


def test_deep_merge_keeps_untouched_keys_and_does_not_change_input():
    base = {"a": {"b": 1, "c": 2}, "d": [1, 2]}
    out = mk.deep_merge(base, {"a": {"b": 9}, "d": [3]})
    assert out == {"a": {"b": 9, "c": 2}, "d": [3]}
    assert base == {"a": {"b": 1, "c": 2}, "d": [1, 2]}


def test_deep_merge_rejects_unknown_key():
    with pytest.raises(mk.ConfigError, match="a.zz"):
        mk.deep_merge({"a": {"b": 1}}, {"a": {"zz": 1}})


def test_list_overrides_reach_inside_lists():
    cfg = mk.build(_tiny_stock(), _tiny_overrides())
    nrtr = mk.find_in_list(cfg["Architecture"]["Head"]["head_list"], "NRTRHead", "")
    concat = mk.find_in_list(cfg["Train"]["dataset"]["transforms"], "RecConAug", "")
    assert nrtr == {"nrtr_dim": 384, "max_text_length": 70}
    assert concat == {"image_shape": [48, 640, 3], "max_text_length": 70}
    mk.validate(cfg, check_files=False)


def test_unknown_list_override_is_an_error():
    with pytest.raises(mk.ConfigError, match="unknown"):
        mk.apply_list_overrides(_tiny_stock(), {"made_up": 1})


@pytest.mark.parametrize("break_it, message", [
    (lambda c: c["Global"].update(max_text_length=80), "image width"),
    (lambda c: c["Global"].update(max_text_length=69), "start/end tokens"),
    (lambda c: c["Train"]["dataset"]["transforms"][1]["RecConAug"].update(max_text_length=25), "RecConAug.max_text_length"),
    (lambda c: c["Train"]["sampler"].update(scales=[[320, 32]]), "scales"),
    (lambda c: c["Global"].update(checkpoints="./output/x"), "checkpoints"),
    (lambda c: c["Metric"].pop("ignore_space"), "ignore_space"),
])
def test_validate_catches_mistakes(break_it, message):
    cfg = mk.build(_tiny_stock(), _tiny_overrides())
    break_it(cfg)
    with pytest.raises(mk.ConfigError, match=message):
        mk.validate(cfg, check_files=False)


def test_validate_reports_missing_files(tmp_path):
    cfg = mk.build(_tiny_stock(), _tiny_overrides())
    cfg["Global"]["pretrained_model"] = "./models/nothing"
    with pytest.raises(mk.ConfigError, match="dictionary not found"):
        mk.validate(cfg, root=tmp_path)


@pytest.mark.skipif(not STOCK.is_file(), reason="third_party/PaddleOCR not cloned (scripts/setup_paddleocr.sh)")
def test_real_stock_and_overrides_merge_and_pass():
    cfg = mk.build(yaml.safe_load(STOCK.read_text(encoding="utf-8")),
                   yaml.safe_load(OVERRIDES.read_text(encoding="utf-8")))
    mk.validate(cfg, check_files=False)
    assert cfg["Global"]["character_dict_path"] == "./data_gen/ben_dict.txt"
    assert cfg["Architecture"]["algorithm"] == "SVTR_LCNet"  # untouched stock value kept
