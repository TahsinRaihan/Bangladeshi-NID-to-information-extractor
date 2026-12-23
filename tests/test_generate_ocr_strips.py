"""Tests for data_gen/generate_ocr_strips.py (Bangla plan Step 6)."""

import random

import numpy as np
import pytest

pytest.importorskip("cv2")

from data_gen import generate_ocr_strips as g  # noqa: E402
from data_gen.corpora.build_corpora import to_bn_digits  # noqa: E402
from nid.bangla_text import from_visual_order, normalize, to_visual_order  # noqa: E402

TINY_CORPORA = {
    "names_bn.txt": ["মোছাঃ ফাতেমা বেগম", "মৃত মকবুল হোসেন", "শ্রীমতী সৃষ্টি শর্মা", "আব্দুর রহমান"],
    "addresses_bn.txt": [
        "বাসা/হোল্ডিং: ৩/১, গ্রাম/রাস্তা: শাহজাহান রোড, ডাকঘর: মোহাম্মদপুর - ১২০৭, মোহাম্মদপুর, ঢাকা",
        "গ্রাম/রাস্তা: দক্ষিণ লক্ষ্মীবাজার, ডাকঘর: সাহাপুর - ৩৮৭৩, চাঁদপুর সদর, চাঁদপুর",
    ],
    "places_bn.txt": ["ঢাকা", "চট্টগ্রাম", "লক্ষ্মীপুর", "কিশোরগঞ্জ"],
    "general_bn.txt": [
        "বাংলাদেশের রাজধানী ঢাকা একটি প্রাচীন শহর",
        "জ্ঞানের আলো ছড়িয়ে পড়ুক সবার মাঝে",
        "ক্ষুদ্র ঋণ কর্মসূচি গ্রামীণ অর্থনীতিতে ভূমিকা রাখে",
        "সূক্ষ্ম কারুকাজের জন্য বিখ্যাত",
    ],
    "streets_bn.txt": ["শাহজাহান রোড", "স্টেশন রোড"],
}

FONTS = g.find_fonts() if g.FONTS_DIR.is_dir() else []
needs_fonts = pytest.mark.skipif(not FONTS, reason="fonts not downloaded (scripts/download_fonts.py)")


@pytest.fixture(scope="module")
def corpora(tmp_path_factory):
    d = tmp_path_factory.mktemp("corpora")
    for name, lines in TINY_CORPORA.items():
        (d / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def texts(corpora):
    return g.TextMaker(corpora)


# ---------------------------------------------------------------- labels

def test_fit_label_short_text_unchanged():
    assert g.fit_label("মোছাঃ ফাতেমা বেগম") == "মোছাঃ ফাতেমা বেগম"


def test_fit_label_normalizes():
    assert g.fit_label("  সময়  ") == normalize("সময়")


def test_fit_label_cuts_at_comma():
    long = ", ".join(["গ্রাম/রাস্তা: শাহজাহান রোড"] * 5)
    out = g.fit_label(long)
    assert len(to_visual_order(out)) <= g.MAX_LABEL_LEN
    assert out.endswith(",") and long.startswith(out)


def test_fit_label_cuts_at_space_without_comma():
    long = " ".join(["কোকিল"] * 30)
    out = g.fit_label(long)
    assert len(to_visual_order(out)) <= g.MAX_LABEL_LEN
    assert long.startswith(out) and not out.endswith(" ")


def test_fit_label_counts_visual_form():
    # ো is one character but two in visual order: a line that fits in Unicode order
    # can be too long in visual order and must be cut
    text = " ".join(["কোকো"] * 13)
    assert len(text) == 64 <= g.MAX_LABEL_LEN
    out = g.fit_label(text)
    assert len(to_visual_order(out)) <= g.MAX_LABEL_LEN < len(to_visual_order(text))


def test_fit_label_one_long_word():
    out = g.fit_label("ক" * 100)
    assert len(out) == g.MAX_LABEL_LEN


def test_label_forms_round_trip():
    uni, vis = g.label_forms("মোছাঃ কিশোরী")
    assert uni == "মোছাঃ কিশোরী" and from_visual_order(vis) == uni and vis != uni


def test_wrap_text():
    lines = g.wrap_text("এক দুই তিন চার পাঁচ", 8)
    assert lines == ["এক দুই", "তিন চার", "পাঁচ"]
    assert " ".join(lines) == "এক দুই তিন চার পাঁচ"


def test_write_label_line_rejects_tab():
    import io
    with pytest.raises(ValueError):
        g.write_label_line(io.StringIO(), "a.jpg", "x\ty")


# ---------------------------------------------------------------- text

@pytest.mark.parametrize("kind", list(g.TEXT_MIX))
def test_every_kind_makes_fitting_text(texts, kind):
    rng = random.Random(1)
    for _ in range(50):
        text = g.fit_label(texts.make(kind, rng))
        assert text and text == normalize(text)
        assert len(to_visual_order(text)) <= g.MAX_LABEL_LEN


def test_text_mix_adds_to_one():
    assert abs(sum(g.TEXT_MIX.values()) - 1) < 1e-9


def test_pick_kind_follows_mix(texts):
    rng = random.Random(0)
    kinds = [texts.pick_kind(rng) for _ in range(5000)]
    for kind, share in g.TEXT_MIX.items():
        assert abs(kinds.count(kind) / 5000 - share) < 0.03


def test_short_dates_use_bangla_digits(texts):
    rng = random.Random(3)
    dates = [t for t in (texts.short(rng) for _ in range(200)) if "/" in t or "-" in t]
    assert dates
    assert all(not any(c.isascii() and c.isdigit() for c in d) for d in dates)


def test_address_line_is_part_of_an_address(texts):
    rng = random.Random(4)
    for _ in range(30):
        line = to_bn_digits(texts.address(rng)).removeprefix("ঠিকানা: ")
        assert any(line in normalize(a) for a in TINY_CORPORA["addresses_bn.txt"])


def test_hard_words_are_hard(texts):
    assert texts.hard_words
    assert all(g.hard_score(w) >= g.HARD_MIN_SCORE for w in texts.hard_words)


def test_coverage_prefers_rare_conjuncts():
    lines = ["কলম কলম", "কলম কলম কলম", "সূক্ষ্ম কলম"]
    w = g.coverage_weights(lines)
    assert w[2] > w[0] and w[2] > w[1]


def test_conjuncts():
    assert g.conjuncts("লক্ষ্মী স্টেশন") == ["ক্ষ্ম", "স্ট"]


# ---------------------------------------------------------------- drawing

def test_background_shape_and_range():
    bg = g.make_background(40, 300, np.random.default_rng(0))
    assert bg.shape == (40, 300, 3) and bg.dtype == np.uint8
    assert bg.mean() > 150  # pale paper


def test_background_patch(tmp_path):
    from PIL import Image
    p = tmp_path / "t.png"
    Image.new("RGB", (50, 20), (10, 200, 30)).save(p)
    patch = g.background_patch((p,), 40, 120, np.random.default_rng(0))
    assert patch.shape == (40, 120, 3)


def test_crop_like_yolo_padding():
    mask = np.zeros((100, 300), np.uint8)
    mask[40:60, 50:250] = 255
    rng = random.Random(0)
    for _ in range(100):
        crop = g.crop_like_yolo(mask, rng)
        assert 20 - 3 <= crop.shape[0] <= 20 + 2 * g.PAD[1]
        assert 200 - 3 <= crop.shape[1] <= 200 + 2 * g.PAD[1]


def test_readable():
    mask = np.zeros((30, 200), np.uint8)
    mask[10:20, 10:190] = 255
    good = np.where(mask[..., None] > 0, 20, 240).astype(np.uint8).repeat(3, axis=2)
    faint = np.where(mask[..., None] > 0, 230, 240).astype(np.uint8).repeat(3, axis=2)
    assert g.readable(good, mask, 20)
    assert not g.readable(faint, mask, 20)


@needs_fonts
def test_find_fonts_skips_english_only():
    names = {f.name for f in FONTS}
    assert "Arimo-Variable" not in names
    assert any(f.main for f in FONTS)


@needs_fonts
def test_pick_font_never_picks_font_missing_chars():
    rng = random.Random(0)
    for _ in range(50):
        font = g.pick_font(FONTS, "ক১", rng)
        assert g.can_draw(font, "ক১")


@needs_fonts
def test_strip_maker_same_seed_same_sample(texts):
    maker = g.StripMaker(texts, FONTS)
    a, b = maker.make(7, 3), maker.make(7, 3)
    assert np.array_equal(a.image, b.image) and a.text == b.text
    assert not np.array_equal(a.image, maker.make(7, 4).image) or a.text != maker.make(7, 4).text


@needs_fonts
def test_strip_maker_samples(texts):
    maker = g.StripMaker(texts, FONTS)
    for i in range(30):
        s = maker.make(1, i)
        assert s.image.dtype == np.uint8 and s.image.ndim == 3
        assert s.image.shape[0] >= 10 and s.image.shape[1] > s.image.shape[0]
        assert s.text == normalize(s.text) and len(to_visual_order(s.text)) <= g.MAX_LABEL_LEN
        assert g.TEXT_HEIGHT[0] <= s.size <= g.TEXT_HEIGHT[1]


@needs_fonts
def test_generate_writes_matching_files(tmp_path, corpora):
    data_dir = tmp_path / "ocr"
    out = data_dir / "synth"
    files = g.generate("smoke", 12, 5, out, data_dir, corpora)
    uni = files[0].read_text(encoding="utf-8").splitlines()
    vis = files[1].read_text(encoding="utf-8").splitlines()
    meta = (out / "synth_smoke.meta.tsv").read_text(encoding="utf-8").splitlines()
    assert len(uni) == len(vis) == 12 and len(meta) == 13
    for u, v in zip(uni, vis):
        path_u, text_u = u.split("\t")
        path_v, text_v = v.split("\t")
        assert path_u == path_v and path_u.startswith("synth/images/smoke_")
        assert (data_dir / path_u).is_file()
        assert from_visual_order(text_v) == text_u
    raw = files[0].read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    with pytest.raises(SystemExit):
        g.generate("smoke", 12, 5, out, data_dir, corpora)


def test_targeted_coverage_cuts_from_corpus_lines(corpora, monkeypatch):
    monkeypatch.setattr(g, "TARGETED_SHARE", 1.0)
    monkeypatch.setattr(g, "TARGET_MIN_LINES", 1)
    texts = g.TextMaker(corpora)
    assert texts.targets
    all_lines = [normalize(x) for lines in TINY_CORPORA.values() for x in lines]
    rng = random.Random(6)
    for _ in range(50):
        line = texts.coverage(rng)
        assert any(line in full for full in all_lines)


def test_rare_targets_weigh_more(corpora, monkeypatch):
    monkeypatch.setattr(g, "TARGET_MIN_LINES", 1)  # the tiny corpus has few lines per unit
    texts = g.TextMaker(corpora)
    weights = [b - a for a, b in zip([0.0] + texts._target_cum, texts._target_cum)]
    by_lines = {t: len(ids) for t, ids in zip(texts.targets, texts._target_lines)}
    rare = min(texts.targets, key=by_lines.get)
    common = max(texts.targets, key=by_lines.get)
    assert by_lines[rare] < by_lines[common]
    assert weights[texts.targets.index(rare)] > weights[texts.targets.index(common)]


def test_corpus_lines_with_non_card_chars_skipped(tmp_path):
    (tmp_path / "x.txt").write_text("ভালো\nতিনি বলেন \"হ্যাঁ\"\nআসামের ৰাজ্য\n", encoding="utf-8")
    assert g._read_lines(tmp_path / "x.txt") == ["ভালো"]


def test_hard_lines_bring_rare_letters(texts, monkeypatch):
    monkeypatch.setattr(g, "RARE_WORD_SHARE", 1.0)
    texts.rare_words = {"\u0994": ["ঔষধ"], "\u098b": ["ঋণ"]}
    rng = random.Random(8)
    lines = [texts.hard(rng) for _ in range(40)]
    assert all("ঔষধ" in line or "ঋণ" in line for line in lines)
    assert any("ঔষধ" in line for line in lines) and any("ঋণ" in line for line in lines)
