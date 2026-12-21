# Experiment 02: What is inside the NID barcode?

Execution Plan Step 5. Run zxing-cpp on every back photo (smart **and** old cards) and find out:

- Does the PDF417 barcode decode? What percent of the time?
- Which fields does it hold (NID number, English name, date of birth, others)?
- Is it plain text, or binary / encrypted?

Rules:
- Use the **original full-resolution photo**, never a resized copy.
- Barcode payloads are personal data. The script prints only **counts and field names**, never values.
  Any raw dump goes to `data/samples/` (not in git).
- Write the findings into `docs/card_fields.md`. `nid/barcode.py`'s parser is built from them.

Run (later, in env-serve): `python check_barcodes.py --images data/real/raw --side back`
