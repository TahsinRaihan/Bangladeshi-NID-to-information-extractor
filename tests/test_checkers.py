"""Tests for check_labels.py, check_coverage.py and build_dict.py (Bangla plan Steps 9-10)."""

import pytest
from PIL import Image

from data_gen import build_dict as bd
from data_gen import check_coverage as cc
from data_gen import check_labels as cl
from nid.bangla_text import to_visual_order


def write(path, text: str):
    path.write_bytes(text.encode("utf-8"))
    return path


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "ocr"
    (d / "synth" / "images").mkdir(parents=True)
    for name in ("a", "b", "c"):
        Image.new("RGB", (100, 30), "white").save(d / "synth" / "images" / f"{name}.jpg")
    Image.new("RGB", (100, 6), "white").save(d / "synth" / "images" / "tiny.jpg")
    return d


GOOD = "synth/images/a.jpg\tমোছাঃ ফাতেমা বেগম\nsynth/images/b.jpg\t১৯/০৩/২০২২\n"


def dict_for(*texts):
    return set("".join(texts)) - {" "}


# ---------------------------------------------------------------- check_labels

def test_good_file_passes(data_dir):
    f = write(data_dir / "synth" / "synth_pilot.txt", GOOD)
    assert cl.check_file(f, data_dir, dict_for(GOOD)) == []


def test_visual_file_passes(data_dir):
    lines = [line.split("\t") for line in GOOD.splitlines()]
    text = "".join(f"{p}\t{to_visual_order(t)}\n" for p, t in lines)
    f = write(data_dir / "synth" / "synth_pilot_visual.txt", text)
    assert cl.check_file(f, data_dir, dict_for(text)) == []
    # the same visual text read as Unicode order: words start with ে
    errors = cl.check_file(f, data_dir, dict_for(text), visual=False)
    assert errors and all("starts with a vowel sign" in e for e in errors)


@pytest.mark.parametrize("label", ["কি", "বাসা/হোল্ডিং: ৩/১", "(পূর্ব) কিশোর-কিশোরী"])
def test_vowel_sign_rule_allows_real_text(label):
    assert not cl._SIGN_STARTS_WORD.search(label)


@pytest.mark.parametrize("content, problem", [
    ("synth/images/a.jpg\tক\tখ\n", "exactly one TAB"),
    ("synth/images/a.jpg\t \n", "empty label"),
    ("synth/images/a.jpg\t" + "ক" * 71 + "\n", "71 characters"),
    ("synth/images/a.jpg\tকX\n", "not in dictionary"),
    ("synth/images/a.jpg\tসময\u09bc\n", "not normalized"),
    ("synth/images/a.jpg\tক\nsynth/images/a.jpg\tখ\n", "listed twice"),
    ("synth/images/zz.jpg\tক\n", "not found"),
    ("synth/images/tiny.jpg\tক\n", "6 px tall"),
])
def test_bad_lines_found(data_dir, content, problem):
    f = write(data_dir / "x.txt", content)
    errors = cl.check_file(f, data_dir, set("কখসময\u09bc\u09df"))
    assert any(problem in e for e in errors), errors


def test_bom_and_crlf_found(data_dir):
    f = data_dir / "x.txt"
    f.write_bytes(b"\xef\xbb\xbf" + "synth/images/a.jpg\tক\r\n".encode("utf-8"))
    errors = cl.check_file(f, data_dir, {"ক"})
    assert any("BOM" in e for e in errors) and any("\\r" in e for e in errors)


def test_skip_images(data_dir):
    f = write(data_dir / "x.txt", "synth/images/zz.jpg\tক\n")
    assert cl.check_file(f, data_dir, {"ক"}, check_images=False) == []


def test_overlap_between_splits(tmp_path):
    a = write(tmp_path / "synth_pilot.txt", "p/1.jpg\tক\np/2.jpg\tখ\n")
    b = write(tmp_path / "synth_val.txt", "p/2.jpg\tখ\n")
    assert len(cl.check_no_overlap([a, b])) == 1


def test_no_overlap_for_visual_pair(tmp_path):
    a = write(tmp_path / "synth_pilot.txt", "p/1.jpg\tকি\n")
    b = write(tmp_path / "synth_pilot_visual.txt", "p/1.jpg\tিক\n")
    assert cl.check_no_overlap([a, b]) == []


@pytest.mark.parametrize("content, problem", [
    ("ক\n\nখ\n", "blank line"),
    ("ক\n \n", "space line"),
    ("ক\nক\n", "2 times"),
    ("কখ\n", "not one character"),
])
def test_dictionary_problems(tmp_path, content, problem):
    _, errors = cl.read_dictionary(write(tmp_path / "d.txt", content))
    assert any(problem in e for e in errors), errors


def test_dictionary_ok(tmp_path):
    chars, errors = cl.read_dictionary(write(tmp_path / "d.txt", "ক\nখ\n"))
    assert chars == {"ক", "খ"} and errors == []


# ---------------------------------------------------------------- build_dict

def test_build_dictionary_sorted_no_space(tmp_path):
    f = write(tmp_path / "l.txt", "a.jpg\tখ ক\nb.jpg\tকগ\n")
    assert bd.build_dictionary([f]) == ["ক", "খ", "গ"]


def test_build_dictionary_rejects_bad_line(tmp_path):
    f = write(tmp_path / "l.txt", "a.jpg no tab\n")
    with pytest.raises(ValueError):
        bd.build_dictionary([f])


def test_unexpected_chars():
    assert bd.unexpected_chars(["ক", "ৗ", "%", "ৰ"]) == ["%", "ৰ"]


def test_written_dictionary_passes_checker(tmp_path):
    out = tmp_path / "d.txt"
    bd.write_dictionary(["ক", "খ"], out)
    assert out.read_bytes() == "ক\nখ\n".encode("utf-8")
    assert cl.read_dictionary(out)[1] == []


# ---------------------------------------------------------------- check_coverage

def test_count_chars_and_conjuncts():
    labels = ["লক্ষ্মী স্টেশন", "স্টার"]
    assert cc.count_chars(labels)["স"] == 2
    assert " " not in cc.count_chars(labels)
    assert cc.count_conjuncts(labels) == {"ক্ষ্ম": 1, "স্ট": 2}


def test_thresholds_scale():
    assert cc.thresholds(50_000, False) == (2000, 500, 200)
    assert cc.thresholds(50_000, True) == (250, 62, 25)
    assert cc.thresholds(800_000, True) == (2000, 500, 200)


def test_coverage_failures():
    labels = ["স্টার"] * 10
    fails = cc.coverage_failures(labels, {"স্ট", "ক্ষ"}, scaled=True)
    conj = next(v for k, v in fails.items() if k.startswith("conjuncts"))
    assert conj == [("ক্ষ", 0)]  # স্ট appears 10 times, scaled minimum is 1
    bangla = next(v for k, v in fails.items() if k.startswith("Bangla"))
    assert ("ক", 0) in bangla and all(ch != "স" for ch, _ in bangla)


def test_common_corpus_conjuncts(tmp_path):
    write(tmp_path / "general_bn.txt", "স্টার\n" * 20 + "ক্ষমা\n")
    assert cc.common_corpus_conjuncts(tmp_path) == {"স্ট"}
