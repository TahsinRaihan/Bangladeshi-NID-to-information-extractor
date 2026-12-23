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
