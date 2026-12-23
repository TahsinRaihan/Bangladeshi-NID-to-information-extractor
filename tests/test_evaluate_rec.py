"""Tests for eval/evaluate_rec.py with made-up predictions (no model)."""

import pytest

from eval import evaluate_rec as er
from nid.bangla_text import to_visual_order


def test_confusion_table_counts_swaps_drops_and_extras():
    pairs = [("বর", "রর"), ("বন", "রন"), ("কি", "ক"), ("ক", "কা")]
    table = er.confusion_table(pairs)
    assert table[0] == ("ব", "র", 2)
    assert ("ি", er.GAP, 1) in table and (er.GAP, "া", 1) in table
    assert er.confusion_table(pairs, top=1) == [("ব", "র", 2)]


@pytest.mark.parametrize("text, kind", [
    ("মোছাঃ ফাতেমা বেগম", "name"),
    ("প্রদানের তারিখ: ১৯/০৩/২০২২", "date"),
    ("বাসা/হোল্ডিং: ৩/১, ডাকঘর: মোহাম্মদপুর", "address"),
])
def test_guess_kind(text, kind):
    assert er.guess_kind(text) == kind


def test_scores_and_vowel_sign_lines():
    pairs = [("কিছু", "কিছু"), ("মোছাঃ", "মছাঃ"), ("বাবা", "বাবা"), ("১২/০৩/২০২২", "১২/০৩/২০২২")]
    m = er.evaluate_pairs(pairs)
    assert m["all"]["n"] == 4 and m["all"]["exact"] == 75
    assert m["all"]["cer"] == pytest.approx(100 / sum(len(t) for t, _ in pairs))
    assert m["vowel_sign_lines"]["n"] == 2 and m["vowel_sign_lines"]["exact"] == 50
    assert m["by_kind"]["date"]["exact"] == 100
    assert m["worst"] == [("মোছাঃ", "মছাঃ")]


def test_visual_order_predictions_are_turned_back(tmp_path):
    labels = {"a.jpg": "কিছু মোছাঃ", "b.jpg": "নাম"}
    preds = {"a.jpg": to_visual_order("কিছু মোছাঃ")}  # b.jpg missing -> empty
    pairs, paths = er.make_pairs(labels, preds, visual_order=True)
    assert pairs[0][0] == pairs[0][1]
    assert pairs[1] == ("নাম", "")
    assert paths == ["a.jpg", "b.jpg"]


def test_cli_with_prediction_file(tmp_path, monkeypatch):
    lab, pred, meta, out = (tmp_path / n for n in ("l.txt", "p.txt", "m.tsv", "r.md"))
    lab.write_text("x/1.jpg\tবর\nx/2.jpg\tকি\n", encoding="utf-8")
    pred.write_text("x/1.jpg\tরর\nx/2.jpg\tকি\n", encoding="utf-8")
    meta.write_text("path\tkind\nx/1.jpg\tname\nx/2.jpg\thard\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["evaluate_rec", "--labels", str(lab), "--pred", str(pred),
                                     "--meta", str(meta), "--out", str(out)])
    er.main()
    text = out.read_text(encoding="utf-8")
    assert "| hard | 1 | 100.00" in text and "| ব (U+09AC) | র (U+09B0) | 1 |" in text


def test_bad_label_line_is_an_error(tmp_path):
    (tmp_path / "l.txt").write_text("no tab here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="TAB"):
        er.read_label_file(tmp_path / "l.txt")


def test_infer_rec_output_drops_score_and_maps_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "ocr").mkdir(parents=True)
    pred = tmp_path / "p.txt"
    pred.write_text("./data/ocr/synth/images/val_000001.jpg\tকি\t0.98\n"
                    "./other/val_000002.jpg\t\t0.0\n", encoding="utf-8")
    preds = er.read_pred_file(pred)
    assert preds["./data/ocr/synth/images/val_000001.jpg"] == "কি"
    labels = {"synth/images/val_000001.jpg": "কি", "synth/images/val_000002.jpg": "বর",
              "synth/images/val_000003.jpg": "না"}
    got = er.align_paths(labels, preds, "data/ocr")
    assert got == {"synth/images/val_000001.jpg": "কি", "synth/images/val_000002.jpg": ""}


def test_two_column_prediction_text_that_looks_like_a_number_is_kept(tmp_path):
    (tmp_path / "p.txt").write_text("a.jpg\t১২৩\n", encoding="utf-8")
    assert er.read_pred_file(tmp_path / "p.txt") == {"a.jpg": "১২৩"}


def test_targets_pass_and_fail():
    pairs = [("মোছাঃ ফাতেমা", "মোছাঃ ফাতেমা")] * 9 + [("করিম", "কবির")]
    m = er.evaluate_pairs(pairs, ["name_bn"] * 10)
    assert m["by_kind"]["name_bn"]["exact"] == 90 and m["targets"]["name_bn"] == "pass"  # CER 2/112 = 1.8%
    assert er.evaluate_pairs(pairs[-1:], ["father_bn"])["targets"]["father_bn"] == "FAIL"
    m = er.evaluate_pairs([("১২/০৩/২০২২", "১২/০৩/২০২২")], ["issue_date"])
    assert m["targets"]["issue_date"] == "pass"
    assert er.evaluate_pairs([("x", "x")], ["hard"])["targets"]["hard"] is None
