"""Tests for data_gen/corpora/build_corpora.py (Laptop prep Step 3). No downloads needed."""

import random
import re
from datetime import date

import pytest

from data_gen.corpora import build_corpora as bc
from nid import bangla_text as bt

TODAY = date(2026, 12, 22)
BN_DIGITS = re.compile(r"^[০-৯]+$")


def tiny_places() -> bc.Places:
    return bc.Places(
        divisions={"6": ("ঢাকা", "Dhaka")},
        districts={"47": ("6", "ঢাকা", "Dhaka"), "1": ("6", "নারায়ণগঞ্জ", "Narayanganj")},
        upazilas={"10": ("47", "সাভার", "Savar"), "11": ("1", "রূপগঞ্জ", "Rupganj")},
        unions={"10": ["আশুলিয়া", "উত্তর ধামসোনা"], "11": ["কায়েতপাড়া"]},
        postcodes=[("47", "10", "Savar", "Savar", "1340"), ("1", "", "Rupganj", "Rupganj", "1460")],
        city_corps={"47": ["ঢাকা উত্তর সিটি কর্পোরেশন"]},
    )


# ---------- fake values ----------

@pytest.mark.parametrize("seed", range(20))
def test_fake_nid_lengths(seed):
    rng = random.Random(seed)
    dob = bc.fake_dob(rng, TODAY)
    smart = bc.fake_nid("smart", dob, rng)
    assert len(smart) == 10 and smart.isdigit() and smart[0] != "0"
    old = bc.fake_nid("old", dob, rng)
    assert len(old) in (13, 17) and old.isdigit()
    if len(old) == 17:
        assert old[:4] == str(dob.year)


def test_fake_nid_bad_type():
    with pytest.raises(ValueError):
        bc.fake_nid("passport", date(1990, 1, 1))


def test_fake_dates_in_range():
    rng = random.Random(0)
    for _ in range(500):
        dob = bc.fake_dob(rng, TODAY)
        assert date(1930, 1, 1) <= dob <= date(2008, 12, 22)
        for card, start in (("old", date(2008, 1, 1)), ("smart", date(2016, 1, 1))):
            issued = bc.fake_issue_date(dob, card, rng, TODAY)
            assert max(start, bc._add_years(dob, 18)) <= issued <= TODAY


def test_add_years_leap_day():
    assert bc._add_years(date(2000, 2, 29), 18) == date(2018, 2, 28)


def test_blood_group():
    assert bc.fake_blood_group(random.Random(0)) in {"A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"}


def test_to_bn_digits():
    assert bc.to_bn_digits("1207") == "১২০৭"


# ---------- names ----------

def test_name_parts_file_loads():
    parts = bc.load_name_parts()
    assert len(parts) > 400
    assert {p.role for p in parts} == {"prefix", "initials", "lead", "core", "given", "second", "family"}
    for must in ["মোঃ", "মো:", "মোছাঃ", "মোছা:", "ডি'কস্তা", "আল-মামুন", "বন্দ্যোপাধ্যায়", "তঞ্চঙ্গ্যা"]:
        assert any(p.bn == bt.normalize(must) for p in parts), must


@pytest.mark.parametrize("community", ["muslim", "hindu", "christian", "indigenous"])
@pytest.mark.parametrize("gender", ["m", "f"])
def test_names_no_repeated_words_and_normalized(community, gender):
    rng = random.Random(1)
    for _ in range(300):
        bn, en = bc.fake_name(gender, community, rng)
        words = bn.split()
        assert len(words) == len(set(words)), bn
        assert bt.normalize(bn) == bn
        assert en and en.isascii()


def test_abdul_is_followed_by_core_name():
    maker = bc.NameMaker()
    core = {p.bn for p in maker.parts if p.role == "core"}
    rng = random.Random(2)
    for _ in range(2000):
        words = maker.make("m", "muslim", rng)[0].split()
        for i, w in enumerate(words[:-1]):
            if w in bc.ABDUL_LEADS:
                assert words[i + 1] in core, words


def test_names_match_community():
    maker = bc.NameMaker()
    hindu_only = {p.bn for p in maker.parts if p.community == "hindu" and p.role == "family"} - \
                 {p.bn for p in maker.parts if p.community != "hindu" and p.role == "family"}
    rng = random.Random(3)
    for _ in range(1000):
        words = set(maker.make("f", "muslim", rng)[0].split())
        assert not words & hindu_only
        assert "শ্রী" not in words and "শ্রীমতী" not in words


# ---------- places and addresses ----------

def test_address_pattern():
    rng = random.Random(4)
    places = tiny_places()
    for _ in range(300):
        a = bc.fake_address_bn(places, rng)
        assert bt.normalize(a) == a
        assert "গ্রাম/রাস্তা: " in a
        m = re.search(r"ডাকঘর: .+? - ([^,]+), ", a)
        assert m and BN_DIGITS.match(m.group(1)), a
        assert bc.from_visual_order(bc.to_visual_order(a)) == a


def test_bbs_rows():
    rows = tiny_places().bbs_rows()
    assert rows[0] == ["ঢাকা", "ঢাকা", "সাভার", "", "1340", "Dhaka", "Dhaka", "Savar", "Savar"]
    assert rows[1][2] == "" and rows[1][7] == "Rupganj"


# ---------- general text ----------

def test_line_chunks_max_length():
    sentence = " ".join(["বাংলাদেশ"] * 40)
    chunks = bc.line_chunks(sentence)
    assert all(len(c) <= 70 for c in chunks)
    assert " ".join(chunks) == sentence


@pytest.mark.parametrize("line, ok", [
    ("বাংলাদেশ দক্ষিণ এশিয়ার একটি দেশ", True),
    ("ঢাকা Bangladesh এর রাজধানী", False),   # Latin letters
    ("বাংলা", False),                       # one word only
    ("১৯৭১ ১৬ ১২ ২০২৬ ৫০০", False),           # mostly digits
    ("তিনি বলেন \"আমি যাব\"", False),        # quotes are not on cards
    ("প্রায় ৫০% মানুষ", False),               # percent sign
    ("আসামের ৰাজ্য সরকার", False),            # Assamese letter
])
def test_good_general_line(line, ok):
    assert bc.good_general_line(bc.normalize(line)) is ok  # real lines are always normalized first


def test_fake_village_does_not_double_an_ending():
    places = tiny_places()
    places.unions["11"] = [bt.normalize("কায়েতপাড়া"), bt.normalize("ঘড়িয়ালডাঙ্গা")]
    rng = random.Random(1)
    villages = {bc.fake_village(places, "11", rng) for _ in range(400)}
    for v in villages:
        for root in places.unions["11"]:
            assert not any(v.endswith(root + e) or v.endswith(root + bt.normalize(e))
                           for e in bc.VILLAGE_ENDINGS), v
    assert any(v.endswith(places.unions["11"][1]) for v in villages)  # the union name itself is still used
