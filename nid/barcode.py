"""PDF417 barcode reading with zxing-cpp (Execution Plan Step 22).

The barcode is a CROSS-CHECK, never the only source of truth.
Always read on the server, from the ORIGINAL full-resolution photo.
Treat the payload as untrusted input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BarcodeData:
    raw: str
    nid_no: str | None = None
    name_en: str | None = None
    dob: str | None = None            # ISO yyyy-mm-dd
    extra: dict[str, str] | None = None


def read_pdf417(crop: np.ndarray) -> str | None:
    """Try zxing-cpp on the crop, then 2x upscale, sharpened, binarized. First success wins."""
    raise NotImplementedError("Execution Plan Step 22")


def parse_payload(raw: str, card_type: str) -> BarcodeData | None:
    """Strict parser built from the real formats found in Execution Plan Step 5.

    Check length, allowed characters and expected fields. Return None on any surprise.
    """
    raise NotImplementedError("Execution Plan Step 5 (learn format) + Step 22 (parser)")
