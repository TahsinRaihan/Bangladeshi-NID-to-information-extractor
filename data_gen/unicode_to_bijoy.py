"""Convert Unicode Bangla to Bijoy encoding so it can be drawn with SutonnyMJ.

Bangla_OCR_Training_Plan.md Step 5, Laptop prep Step 4. The LABEL always stays Unicode;
only the drawn text is Bijoy.

Uses the `bijoy-unicode` package (MIT, KovaPDF, pinned in requirements/env-paddle.txt).
Before drawing a line in SutonnyMJ, the generator must call can_draw_in_bijoy(line):
  - Bijoy fonts put Bangla letters on the A-Z / a-z codes, so English letters cannot be drawn.
  - A few rare forms do not survive the conversion (র‍্য as in র‍্যাব comes out as a reph,
    ক্ষ্ম, a visible hasant like শাহ্তলা). Those lines are drawn with a Unicode font instead.
The check converts to Bijoy and back and requires the exact same text.

flavour: "modern" (default) or "classic" for older SutonnyMJ files, which keep a few conjuncts
(e.g. ক্ষ) at different codes. Pick the one that matches the licensed font file we get; check
it with the test page (render_test_page.py) and a Bangla reader.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bijoy_unicode  # noqa: E402

from nid.bangla_text import normalize  # noqa: E402

_LATIN = re.compile("[A-Za-z]")


def unicode_to_bijoy(text: str, flavour: str = "modern") -> str:
    """Unicode Bangla -> Bijoy (SutonnyMJ) text. Input is normalize()d first."""
    return bijoy_unicode.to_bijoy(normalize(text), flavour=flavour)


def bijoy_to_unicode(text: str) -> str:
    """Bijoy -> normalized Unicode (used to check conversions)."""
    return normalize(bijoy_unicode.to_unicode(text))


def can_draw_in_bijoy(text: str, flavour: str = "modern") -> bool:
    """True if this line can be drawn in a Bijoy font without changing what it says."""
    text = normalize(text)
    if _LATIN.search(text):
        return False
    return bijoy_to_unicode(unicode_to_bijoy(text, flavour)) == text
