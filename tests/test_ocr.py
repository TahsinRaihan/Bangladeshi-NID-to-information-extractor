"""Tests for the model-free helpers in nid/ocr.py (Execution Plan Steps 17 and 22).

Model tests (real ONNX recognizers) belong in eval/, not here.
"""

import pytest

from nid.ocr import RecResult, apply_allowed_chars


def test_rec_result_scores():
    r = RecResult("ab", [0.5, 1.0])
    assert r.min_score == 0.5
    assert r.mean_score == 0.75
    assert RecResult("").min_score == 0.0


@pytest.mark.skip(reason="apply_allowed_chars not implemented yet (Execution Plan Step 17)")
def test_allowed_chars_drops_and_flags():
    result, had_bad = apply_allowed_chars(RecResult("12a34", [0.9, 0.9, 0.4, 0.9, 0.9]), "0123456789")
    assert result.text == "1234"
    assert len(result.char_scores) == 4
    assert had_bad


@pytest.mark.skip(reason="apply_allowed_chars not implemented yet (Execution Plan Step 17)")
def test_allowed_chars_clean_input():
    result, had_bad = apply_allowed_chars(RecResult("1234", [0.9] * 4), "0123456789")
    assert result.text == "1234"
    assert not had_bad
