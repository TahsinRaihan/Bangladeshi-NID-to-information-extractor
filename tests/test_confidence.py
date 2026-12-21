"""Tests for nid/confidence.py (Execution Plan Step 25). Remove the skip marker when implemented."""

import pytest

from nid.confidence import Signals, field_confidence, needs_review

pytestmark = pytest.mark.skip(reason="confidence not implemented yet (Execution Plan Step 25)")

THRESHOLDS = {"nid_no": 0.95, "name_bn": 0.90}


def _good(**changes) -> Signals:
    values = dict(min_char_score=0.99, mean_char_score=0.995, validation_passed=True)
    values.update(changes)
    return Signals(**values)


def test_score_in_range():
    assert 0.0 <= field_confidence("name_bn", _good()) <= 1.0


def test_clean_field_not_flagged():
    s = _good()
    assert not needs_review("name_bn", field_confidence("name_bn", s), s, THRESHOLDS)


def test_barcode_mismatch_always_flags():
    s = _good(barcode_agrees=False)
    assert needs_review("nid_no", 1.0, s, THRESHOLDS)


def test_failed_validation_lowers_score():
    assert field_confidence("nid_no", _good(validation_passed=False)) < field_confidence("nid_no", _good())
