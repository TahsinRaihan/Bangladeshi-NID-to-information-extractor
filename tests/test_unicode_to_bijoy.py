"""Tests for data_gen/unicode_to_bijoy.py (Bangla plan Step 5). Needs bijoy-unicode (env-paddle)."""

import re
from pathlib import Path

import pytest

pytest.importorskip("bijoy_unicode")

from data_gen import unicode_to_bijoy as ub  # noqa: E402
from nid import bangla_text as bt  # noqa: E402

SEEDS_DIR = Path(__file__).resolve().parents[1] / "data_gen" / "corpora" / "seeds"


@pytest.mark.parametrize("unicode, bijoy", [
    ("আমার", "Avgvi"),
    ("আমার সোনার বাংলা", "Avgvi †mvbvi evsjv"),
    ("মোছাঃ মনোয়ারা বেগম", "†gvQvt g‡bvqviv †eMg"),
    ("হঠাৎ", "nVvr"),
    ("কো", "†Kv"),
    ("র্কি", "wK©"),
    ("ডাকঘর: তেজগাঁও - ১২১৫", "WvKNi: †ZRMvuI - 1215"),
])
def test_known_conversions(unicode, bijoy):
    assert ub.unicode_to_bijoy(unicode) == bijoy


def test_input_is_normalized_first():
    # য় typed as য + ় gives the same Bijoy text as the one-character য়
    assert ub.unicode_to_bijoy("মনো\u09af\u09bcারা") == ub.unicode_to_bijoy("মনো\u09dfারা")


@pytest.mark.parametrize("text, ok", [
    ("মোছাঃ ফাতেমা বেগম", True),
    ("বাসা/হোল্ডিং: ৪৫/এ, ডাকঘর: তেজগাঁও - ১২১৫", True),
    ("ডি'কস্তা আল-মামুন", True),
    ("রক্তের গ্রুপ / Blood Group: AB+", False),   # English letters
    ("\u09b0\u09cd\u200d\u09af\u09be\u09ac", False),  # র‍্যাব comes back as a reph
])
def test_can_draw_in_bijoy(text, ok):
    assert ub.can_draw_in_bijoy(text) is ok


@pytest.mark.parametrize("flavour", ["modern", "classic"])
def test_seed_lines_without_english_all_drawable(flavour):
    failed = []
    for path in sorted(SEEDS_DIR.glob("*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#") or re.search("[A-Za-z]", line):
                continue
            if not ub.can_draw_in_bijoy(line, flavour):
                failed.append(line)
    assert failed == []


def test_corpus_mostly_drawable():
    path = Path(__file__).resolve().parents[1] / "data" / "corpora" / "names_bn.txt"
    if not path.exists():
        pytest.skip("corpus not built yet")
    lines = path.read_text(encoding="utf-8").splitlines()[:3000]
    ok = sum(ub.can_draw_in_bijoy(line) for line in lines)
    assert ok / len(lines) > 0.99
    assert bt.normalize(lines[0]) == lines[0]
