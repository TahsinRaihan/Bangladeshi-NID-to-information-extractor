"""Tests for nid/geometry.py (Execution Plan Step 20). Remove the skip marker when implemented."""

import numpy as np
import pytest

from nid import geometry

pytestmark = pytest.mark.skip(reason="geometry not implemented yet (Execution Plan Step 20)")

W, H = 1600, 1009


def _apply(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts_h = np.hstack([pts, np.ones((len(pts), 1))]) @ h.T
    return pts_h[:, :2] / pts_h[:, 2:]


def test_homography_maps_corners_to_rectangle():
    corners = np.array([[100, 120], [900, 80], [950, 600], [80, 650]], dtype=np.float32)
    h = geometry.compute_homography(corners, W, H)
    target = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    assert np.allclose(_apply(h, corners), target, atol=1.0)


def test_warp_output_size():
    image = np.zeros((1200, 1600, 3), dtype=np.uint8)
    corners = np.array([[0, 0], [1599, 0], [1599, 1199], [0, 1199]], dtype=np.float32)
    flat = geometry.warp_card(image, geometry.compute_homography(corners, W, H), W, H)
    assert flat.shape == (H, W, 3)


def test_box_round_trip_to_original():
    corners = np.array([[100, 120], [900, 80], [950, 600], [80, 650]], dtype=np.float32)
    h = geometry.compute_homography(corners, W, H)
    polygon = geometry.box_to_original((0, 0, W - 1, H - 1), h)
    assert np.allclose(polygon, corners, atol=1.0)
