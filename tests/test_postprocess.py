"""Tests for nid/postprocess.py (Execution Plan Step 23). Remove the skip marker when implemented.

Values below are made up. Never put real NID data in tests.
"""

from datetime import date

import pytest

from nid import postprocess as pp

pytestmark = pytest.mark.skip(reason="postprocess not implemented yet (Execution Plan Step 23)")


@pytest.mark.parametrize("text, card_type, expected", [
    ("১২৩৪৫৬৭৮৯০", "smart", ("1234567890", True)),
    ("123 456 7890", "smart", ("1234567890", True)),
    ("1234567890123", "smart", ("1234567890123", False)),
    ("1234567890123", "old", ("1234567890123", True)),
    ("19881234567890123", "old", ("19881234567890123", True)),
])
def test_clean_nid(text, card_type, expected):
    assert pp.clean_nid(text, card_type) == expected


def test_nid_year_must_match_dob():
    assert pp.check_nid_year("19881234567890123", date(1988, 10, 4))
    assert not pp.check_nid_year("19901234567890123", date(1988, 10, 4))


def test_parse_dob():
    assert pp.parse_dob("04 Oct 1988") == date(1988, 10, 4)
    assert pp.parse_dob("31 Feb 1988") is None


def test_blood_group_fixes_zero():
    assert pp.clean_blood_group("0+") == "O+"
    assert pp.clean_blood_group("C+") is None


def test_name_prefixes():
    assert pp.clean_name_bn("মোছাঃ ফাতেমা বেগম") == ("মোছাঃ ফাতেমা বেগম", "ফাতেমা বেগম", False)
    assert pp.clean_name_bn("মৃত মকবুল হোসেন") == ("মৃত মকবুল হোসেন", "মকবুল হোসেন", True)
