"""Build text corpora for synthetic data (Bangla_OCR_Training_Plan.md Step 4).

Outputs (data/corpora/, gitignored):
  names_first_bn.txt, names_family_bn.txt, name_prefixes_bn.txt
  places.json (division/district/upazila/union/post office + post code, from BBS geocode)
  villages_roads_bn.txt, general_text_bn.txt
  SOURCES.md (source + license of every list)

Also provides fake value generators: NID numbers (10/13/17 digits, 17 starts with DOB year),
DOB (1930..today-18y), issue dates (2008..today), blood groups, full addresses in card pattern.
All text is passed through nid.bangla_text.normalize().
"""

from __future__ import annotations

import argparse
from datetime import date


def fake_nid(card_type: str, dob: date) -> str:
    raise NotImplementedError("Bangla plan Step 4")


def fake_dob() -> date:
    raise NotImplementedError("Bangla plan Step 4")


def fake_issue_date(dob: date) -> date:
    raise NotImplementedError("Bangla plan Step 4")


def fake_name_bn(gender: str) -> str:
    """Optional prefix + first name + optional family name."""
    raise NotImplementedError("Bangla plan Step 4")


def fake_address_bn() -> str:
    """'বাসা/হোল্ডিং: ..., গ্রাম/রাস্তা: ..., ডাকঘর: ... - ১২০৭, <upazila>, <district>'"""
    raise NotImplementedError("Bangla plan Step 4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/corpora")
    parser.parse_args()
    raise NotImplementedError("Bangla plan Step 4")


if __name__ == "__main__":
    main()
