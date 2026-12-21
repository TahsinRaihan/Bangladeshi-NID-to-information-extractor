"""Tests for nid/quality.py (Execution Plan Step 19). Remove the skip marker when implemented."""

import numpy as np
import pytest

from nid import quality
from nid.schemas import RejectReason

pytestmark = pytest.mark.skip(reason="quality not implemented yet (Execution Plan Step 19)")


def test_too_small():
    image = np.zeros((500, 800, 3), dtype=np.uint8)
    assert quality.check_resolution(image, min_short_side_px=720) == RejectReason.TOO_SMALL


def test_big_enough():
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert quality.check_resolution(image, min_short_side_px=720) is None


def test_sharp_scores_higher_than_flat():
    flat = np.full((200, 200, 3), 128, dtype=np.uint8)
    checker = (np.indices((200, 200)).sum(axis=0) % 2 * 255).astype(np.uint8)
    sharp = np.dstack([checker] * 3)
    assert quality.blur_score(sharp) > quality.blur_score(flat)


def test_garbage_bytes_rejected():
    with pytest.raises(ValueError):
        quality.decode_image(b"not an image", max_file_mb=10)
