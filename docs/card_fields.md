# Card Fields and Barcode Findings

Fill this in from real consented cards (Execution Plan Step 5). Every later step uses it. If a field is added or removed, update `nid/fields.py` and `configs/fields.yaml` together; the tests check they match.

**Status:** not filled yet. The lists below are the starting assumption.

## Fields per card type and side

| Field | Smart front | Smart back | Old front | Old back | Printed label on card | Script / digits |
|---|---|---|---|---|---|---|
| `name_bn` | ✓? | | ✓? | | নাম | Bangla |
| `name_en` | ✓? | | ✓? | | Name | English |
| `father_bn` | ✓? | | ✓? | | পিতা | Bangla |
| `mother_bn` | ✓? | | ✓? | | মাতা | Bangla |
| `spouse_bn` | ? | | ? | | স্বামী / স্ত্রী | Bangla |
| `dob` | ✓? | | ✓? | | Date of Birth | English (e.g. 04 Oct 1988) |
| `nid_no` | ✓? (10 digits) | | ✓? (13/17 digits) | | ID NO / NID No | English digits |
| `portrait` | ✓? | | ✓? | | | ignored |
| `signature` | ✓? | | ✓? | | | ignored |
| `address_bn` | | ✓? | | ✓? | ঠিকানা | Bangla, multi-line |
| `blood_group` | | ✓? | | ✓? | রক্তের গ্রুপ / Blood Group | English |
| `birth_place` | | ✓? | | ✓? | জন্মস্থান | Bangla |
| `issue_date` | | ✓? | | ✓? | প্রদানের তারিখ | Bangla digits |
| `barcode` | | ✓? | | ✓ (seen on sample) | | PDF417 |

Replace `✓?` with ✓ or ✗ after checking real cards. Note any old-card print variants (different layouts) found.

## Barcode findings

| Question | Smart NID | Old NID |
|---|---|---|
| Decodes with zxing-cpp from the full-resolution photo? (% of photos) | | |
| Format: plain text / binary / encrypted? | | |
| Fields inside (NID no, English name, DOB, others?) | | |
| Example structure (with **fake** values only) | | |

## NID number structure (verify before using in checks)

- 13-digit: district code (2) + RMO (1) + upazila (2) + union/ward (2) + serial (6)? **To verify.**
- 17-digit: birth year (4) + the 13 digits above? **To verify.**
