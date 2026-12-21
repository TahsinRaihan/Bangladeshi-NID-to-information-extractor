"""Clean and validate field values (Execution Plan Step 23)."""

from __future__ import annotations

from datetime import date

from nid.barcode import BarcodeData
from nid.schemas import AddressResult

NAME_PREFIXES_BN = ("মোঃ", "মোছাঃ", "মোসাম্মৎ", "মৃত", "শেখ", "সৈয়দ", "ডাঃ", "আলহাজ্ব")
DECEASED_PREFIX_BN = "মৃত"
ADDRESS_LABELS_BN = ("বাসা/হোল্ডিং", "গ্রাম/রাস্তা", "ডাকঘর")


def clean_nid(text: str, card_type: str) -> tuple[str, bool]:
    """Bangla->ASCII digits, drop spaces. Check 10 (smart) or 13/17 (old) digits."""
    raise NotImplementedError("Execution Plan Step 23")


def check_nid_year(nid_no: str, dob: date | None) -> bool:
    """For 17-digit NIDs, the first 4 digits must equal the DOB year."""
    raise NotImplementedError("Execution Plan Step 23")


def parse_dob(text: str) -> date | None:
    """Parse '04 Oct 1988' style dates. Not in the future, age 18-120."""
    raise NotImplementedError("Execution Plan Step 23")


def parse_issue_date(text: str, dob: date | None) -> date | None:
    """Bangla digits -> ASCII, parse dd/mm/yyyy. After DOB, not in the future, not before 2008."""
    raise NotImplementedError("Execution Plan Step 23")


def clean_blood_group(text: str) -> str | None:
    """Fix common confusions (0 -> O). Must be one of the 8 valid groups."""
    raise NotImplementedError("Execution Plan Step 23")


def clean_name_bn(text: str) -> tuple[str, str, bool]:
    """Return (raw normalized, name without prefixes, deceased flag)."""
    raise NotImplementedError("Execution Plan Step 23")


def clean_name_en(text: str) -> str:
    raise NotImplementedError("Execution Plan Step 23")


def match_place(text: str, kind: str) -> tuple[str, float]:
    """Fuzzy-match a place (district/upazila/post office) against the BBS list (rapidfuzz)."""
    raise NotImplementedError("Execution Plan Step 23")


def parse_address(lines: list[str]) -> AddressResult:
    """Split by printed labels, then upazila/district from the end; fuzzy-match places; check post code."""
    raise NotImplementedError("Execution Plan Step 23")


def cross_check(fields: dict[str, str], barcode: BarcodeData | None) -> list[str]:
    """Barcode vs OCR (NID, DOB, English name) and other consistency checks. Returns flags."""
    raise NotImplementedError("Execution Plan Step 23")
