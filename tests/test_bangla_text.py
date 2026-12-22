"""Tests for nid/bangla_text.py (Bangla_OCR_Training_Plan.md Step 3)."""

from pathlib import Path

import pytest

from nid import bangla_text as bt

SEEDS_DIR = Path(__file__).resolve().parents[1] / "data_gen" / "corpora" / "seeds"


def seed_lines():
    lines = []
    for path in sorted(SEEDS_DIR.glob("*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                lines.append(line)
    return lines


# ---------- digits ----------

def test_digits():
    assert bt.bn_to_ascii_digits("১২০৭") == "1207"
    assert bt.bn_to_ascii_digits("ডাকঘর - ১২০৭, 19") == "ডাকঘর - 1207, 19"


# ---------- normalize ----------

def test_normalize_spaces_and_zero_width():
    assert bt.normalize("  ফাতেমা\u200c   বেগম ") == "ফাতেমা বেগম"


def test_normalize_odd_spaces_and_invisible_chars():
    # no-break space, tab, newline, zero-width space, BOM, soft hyphen
    assert bt.normalize("\ufeffরহিম\u00a0\tকরিম\n\u200bউদ্দিন\u00ad") == "রহিম করিম উদ্দিন"


@pytest.mark.parametrize("two, one", [
    ("\u09af\u09bc", "\u09df"),  # য়
    ("\u09a1\u09bc", "\u09dc"),  # ড়
    ("\u09a2\u09bc", "\u09dd"),  # ঢ়
])
def test_normalize_nukta_letters_become_one_char(two, one):
    assert bt.normalize(two) == one
    assert bt.normalize(one) == one


def test_normalize_ya_nukta_forms_equal():
    assert bt.normalize("\u09df") == bt.normalize("\u09af\u09bc")  # য় single vs য + ়


def test_normalize_nukta_inside_word():
    # মনোয়ারা typed with য + ়
    assert bt.normalize("মনো\u09af\u09bcারা") == "মনো\u09dfারা"


def test_normalize_khanda_ta():
    assert bt.normalize("হঠা\u09a4\u09cd\u200d") == "হঠা\u09ce"
    assert bt.normalize("মোসাম্ম\u09a4\u09cd\u200d") == "মোসাম্ম\u09ce"
    assert bt.normalize("হঠা\u09ce") == "হঠা\u09ce"


def test_normalize_keeps_zwj_in_ra_ya():
    # র‍্যাব (র + ্ + ZWJ + য) looks different from র্যাব (reph), so the ZWJ stays
    rab = "\u09b0\u09cd\u200d\u09af\u09be\u09ac"
    assert bt.normalize(rab) == rab
    # every other ZWJ goes
    assert bt.normalize("ক\u200dখ") == "কখ"
    assert bt.normalize("\u09b0\u09cd\u200dক") == "\u09b0\u09cdক"


def test_normalize_composes_split_o_vowel():
    # ো typed as ে + া
    assert bt.normalize("ক\u09c7\u09be") == "ক\u09cb"
    assert bt.normalize("ক\u09c7\u09d7") == "ক\u09cc"


def test_normalize_is_idempotent():
    text = "  মোছাঃ  মনো\u09af\u09bcারা\u200c বেগম, হঠা\u09a4\u09cd\u200d "
    once = bt.normalize(text)
    assert bt.normalize(once) == once


# ---------- visual order ----------

@pytest.mark.parametrize("logical, visual", [
    ("কি", "িক"),
    ("ক্ষি", "িক্ষ"),
    ("কো", "েকা"),
    ("কৌ", "েকৗ"),
    ("মোছাঃ", "েমাছাঃ"),
    ("কৈ", "ৈক"),
    ("র্কি", "ির্ক"),          # reph: sign goes before the whole cluster
    ("ক্যে", "েক্য"),          # ya-phala
    ("প্রে", "েপ্র"),          # ra-phala
    ("স্ত্রৈ", "ৈস্ত্র"),      # three-letter cluster
    ("\u09dfে", "ে\u09df"),    # য় (one char) + ে
    ("কেকা", "েককা"),          # ে moves past one consonant only
    ("বিবি", "িবিব"),
])
def test_visual_order_examples(logical, visual):
    assert bt.to_visual_order(logical) == visual
    assert bt.from_visual_order(visual) == logical


def test_visual_order_leaves_other_text_alone():
    for text in ["কা", "ক্ষ", "আমি 123 ABC", "", "০১২৩"]:
        assert bt.from_visual_order(bt.to_visual_order(text)) == text
    assert bt.to_visual_order("আমি 123 ABC") == "আিম 123 ABC"


@pytest.mark.parametrize("text", ["মোছাঃ ফাতেমা বেগম", "মৃত মকবুল হোসেন", "ক্ষ্ম র্কি ক্যা প্রে", "ডাকঘর: মোহাম্মদপুর - ১২০৭"])
def test_round_trip(text):
    assert bt.from_visual_order(bt.to_visual_order(text)) == text


def test_seed_lists_exist():
    assert len(seed_lines()) > 50


def test_round_trip_all_seed_lines():
    failed = []
    for line in seed_lines():
        text = bt.normalize(line)
        if bt.from_visual_order(bt.to_visual_order(text)) != text:
            failed.append(line)
    assert failed == []


CORPORA_DIR = Path(__file__).resolve().parents[1] / "data" / "corpora"
CORPUS_FILES = ["names_bn.txt", "prefixes_bn.txt", "places_bn.txt", "streets_bn.txt",
                "addresses_bn.txt", "general_bn.txt"]


@pytest.mark.parametrize("name", CORPUS_FILES)
def test_round_trip_full_corpus(name):
    """Bangla plan Step 3: round trip must hold for 100% of the corpus lines (built in Step 3)."""
    path = CORPORA_DIR / name
    if not path.exists():
        pytest.skip(f"{path} not built yet (run data_gen/corpora/build_corpora.py)")
    failed = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = bt.normalize(line)
        if text != line or bt.from_visual_order(bt.to_visual_order(text)) != text:
            failed.append(line)
    assert failed == [], f"{len(failed)} lines fail, first: {failed[:5]}"


def test_normalize_idempotent_on_seed_lines():
    for line in seed_lines():
        once = bt.normalize(line)
        assert bt.normalize(once) == once


def test_normalize_removes_direction_marks():
    assert bt.normalize("\u200fরহিম\u200e \u202bকরিম\u202c\u2067") == "রহিম করিম"


def test_label_chars():
    # 11 vowels + 36 consonants + 14 signs + 10 digits
    assert len(bt.BANGLA_LABEL_CHARS) == len(set(bt.BANGLA_LABEL_CHARS)) == 71
    assert bt.has_only_label_chars(bt.normalize("মোছাঃ মনোয়ারা বেগম, বাসা/হোল্ডিং: ৩/১ (পূর্ব)"))
    assert bt.has_only_label_chars(bt.normalize("র্\u200dযাব"))
    for bad in ["ৰ", "ৱ", "ঌ", "%", ";", '"', "\u09f7", "A"]:
        assert not bt.has_only_label_chars("ক" + bad)


def test_label_chars_use_one_char_nukta_letters():
    assert "\u09df" in bt.LABEL_CHARS and "\u09bc" not in bt.LABEL_CHARS


def test_conjuncts():
    assert bt.conjuncts("লক্ষ্মী স্টেশন") == ["ক্ষ্ম", "স্ট"]
    assert bt.conjuncts("কলম") == []
    assert bt.conjuncts(bt.normalize("র্\u200dযাব")) == ["র্\u200dয"]


def test_sign_starts_word():
    assert bt.sign_starts_word("স্যাচুরেশন িনোভেশন")
    assert bt.sign_starts_word(bt.to_visual_order("কিশোর"))
    for ok in ["কিশোর", "বাসা/হোল্ডিং: ৩/১", "(পূর্ব) কিশোর-কিশোরী", ""]:
        assert not bt.sign_starts_word(ok)
