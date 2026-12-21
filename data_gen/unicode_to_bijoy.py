"""Convert Unicode Bangla to Bijoy encoding so it can be drawn with SutonnyMJ.

Bangla_OCR_Training_Plan.md Step 5. The LABEL always stays Unicode; only the drawn text is Bijoy.
Test: render the conjunct test page and have a Bangla reader check it.
"""

from __future__ import annotations


def unicode_to_bijoy(text: str) -> str:
    raise NotImplementedError("Bangla plan Step 5")
