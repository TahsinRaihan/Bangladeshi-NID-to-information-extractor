"""Tests for nid/bangla_text.py (Bangla_OCR_Training_Plan.md Step 3).

Skipped until bangla_text is implemented. Remove the skip marker in Step 3.
"""

import pytest

from nid import bangla_text as bt

pytestmark = pytest.mark.skip(reason="bangla_text not implemented yet (Bangla plan Step 3)")


def test_digits():
    assert bt.bn_to_ascii_digits("১২০৭") == "1207"


def test_normalize_spaces_and_zero_width():
    assert bt.normalize("  ফাতেমা\u200c   বেগম ") == "ফাতেমা বেগম"


def test_normalize_ya_nukta_forms_equal():
    assert bt.normalize("\u09df") == bt.normalize("\u09af\u09bc")  # য় single vs য + ়


@pytest.mark.parametrize("logical, visual", [
    ("কি", "িক"),
    ("ক্ষি", "িক্ষ"),
    ("কো", "েকা"),
    ("কৌ", "েকৗ"),
    ("মোছাঃ", "েমাছাঃ"),
])
def test_visual_order_examples(logical, visual):
    assert bt.to_visual_order(logical) == visual
    assert bt.from_visual_order(visual) == logical


@pytest.mark.parametrize("text", ["মোছাঃ ফাতেমা বেগম", "মৃত মকবুল হোসেন", "ক্ষ্ম র্কি ক্যা প্রে", "ডাকঘর: মোহাম্মদপুর - ১২০৭"])
def test_round_trip(text):
    assert bt.from_visual_order(bt.to_visual_order(text)) == text
