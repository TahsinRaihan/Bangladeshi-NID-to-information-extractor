"""Tests for eval/evaluate.py with made-up predictions. Values are fake; never put real NID data here."""

import json

import pytest

from eval import evaluate as ev


def _truth(id_, **fields):
    return {"id": id_, "card_type": "old", "phone_model": "PhoneA",
            "fields": {"nid_no": "1234567890123", "dob": "04 Oct 1988", "name_bn": "মোছাঃ ফাতেমা বেগম",
                       "issue_date": "১৯/০৩/২০২২", **fields}}


def _pred(id_, latency=0.5, **overrides):
    result = {"status": "ok", "card_type": "old", "needs_review": False,
              "nid_number": {"value": "1234567890123", "confidence": 0.99},
              "date_of_birth": {"value": "1988-10-04", "confidence": 0.99},
              "name_bn": {"value": "মোছাঃ ফাতেমা বেগম", "confidence": 0.95},
              "issue_date": {"value": "2022-03-19", "confidence": 0.9}}
    result.update(overrides)
    return {"id": id_, "latency_s": latency, "result": result}


def test_cer():
    assert ev.cer("abc", "abc") == 0
    assert ev.cer("abd", "abc") == pytest.approx(1 / 3)
    assert ev.cer("", "") == 0 and ev.cer("x", "") == 1


@pytest.mark.parametrize("name, a, b", [
    ("dob", "04 Oct 1988", "1988-10-04"),
    ("issue_date", "১৯/০৩/২০২২", "2022-03-19"),
    ("nid_no", "১২৩ ৪৫৬ ৭৮৯০", "1234567890"),
    ("blood_group", "o +", "O+"),
    ("name_en", "Mst  Fatema Begum", "MST FATEMA BEGUM"),
    ("name_bn", "মোছাঃ  ফাতেমা", "মোছাঃ ফাতেমা"),
])
def test_canonical_forms_match(name, a, b):
    assert ev.canonical(name, a) == ev.canonical(name, b)


def test_bad_date_is_kept_as_text():
    assert ev.canonical("dob", "31 Feb 1988") == "31 Feb 1988"
    assert ev.canonical("dob", None) is None


def test_all_correct():
    m = ev.evaluate([_pred("a"), _pred("b", latency=1.0)], [_truth("a"), _truth("b")])
    assert m["all_fields"]["exact"] == 100 and m["all_fields"]["false_conf"] == 0
    assert m["cards"]["review_rate"] == 0 and m["cards"]["detection"] == 100
    assert m["cards"]["latency_p95"] == pytest.approx(0.975)
    assert m["targets"]["nid_no"] is True


def test_wrong_but_flagged_is_not_false_confidence():
    bad = _pred("a", nid_number={"value": "1234567890124", "confidence": 0.4, "flags": ["low_confidence"]})
    m = ev.evaluate([bad], [_truth("a")])
    nid = m["fields"]["nid_no"]
    assert nid["exact"] == 0 and nid["flagged"] == 100 and nid["false_conf"] == 0
    assert m["cards"]["review_rate"] == 100


def test_wrong_and_unflagged_is_false_confidence():
    bad = _pred("a", date_of_birth={"value": "1988-10-05", "confidence": 0.99})
    m = ev.evaluate([bad, _pred("b")], [_truth("a"), _truth("b")])
    dob = m["fields"]["dob"]
    assert dob["false_conf"] == 50 and dob["exact_unflagged"] == 50
    assert m["targets"]["dob"] is False
    assert [o.name for o in m["worst"]] == ["dob"]


def test_missing_field_counts_as_flagged():
    p = _pred("a")
    del p["result"]["name_bn"]
    m = ev.evaluate([p], [_truth("a")])
    assert m["fields"]["name_bn"]["flagged"] == 100 and m["fields"]["name_bn"]["false_conf"] == 0
    assert m["fields"]["name_bn"]["cer"] == 100


def test_rejected_and_missing_cards():
    rejected = {"id": "a", "result": {"status": "rejected", "side": "back", "reason": "TOO_BLURRY"}}
    m = ev.evaluate([rejected], [_truth("a"), _truth("b")])
    c = m["cards"]
    assert c["rejected"] == 100 and c["missing_predictions"] == 1 and c["detection"] == 0
    assert c["rejected_reasons"] == {"TOO_BLURRY": 1, "NO_PREDICTION": 1}
    assert m["all_fields"]["false_conf"] == 0  # nothing was trusted


def test_detected_sides_and_cer_on_bangla():
    t = _truth("a", address_bn="বাসা/হোল্ডিং: ৩/১, ডাকঘর: মোহাম্মদপুর")
    t["detected"] = {"front": "old_front", "back": "old_back"}
    p = _pred("a", address={"raw": "বাসা/হোল্ডিং: ৩/১, ডাকঘর: মোহাম্মদপূর", "confidence": 0.8},
              detected={"front": "old_front", "back": "smart_back"})
    m = ev.evaluate([p], [t])
    assert m["cards"]["detection"] == 0
    assert 0 < m["fields"]["address_bn"]["cer"] < 5
    assert set(m["breakdowns"]["side"]) == {"front", "back"}


def test_report_and_cli(tmp_path, monkeypatch, capsys):
    pred, truth = tmp_path / "p.jsonl", tmp_path / "t.jsonl"
    pred.write_text(json.dumps(_pred("a"), ensure_ascii=False) + "\n", encoding="utf-8")
    truth.write_text(json.dumps(_truth("a"), ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "r.md"
    monkeypatch.setattr("sys.argv", ["evaluate", "--pred", str(pred), "--truth", str(truth), "--out", str(out)])
    ev.main()
    text = out.read_text(encoding="utf-8")
    assert "| `nid_no` | 1 | 100.00" in text and "## By phone model" in text
    assert "1 cards" in capsys.readouterr().out
