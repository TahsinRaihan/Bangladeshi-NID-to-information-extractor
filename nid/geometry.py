"""OpenCV straightening: corners -> homography -> flat card (Execution Plan Step 20)."""

from __future__ import annotations

import numpy as np

# Corners are in the CARD's own order: top-left, top-right, bottom-right, bottom-left.
Corners = np.ndarray  # shape (4, 2), float32, original-photo pixel coordinates
Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def refine_corners(image: np.ndarray, corners: Corners) -> Corners:
    """Optional: snap each corner to the strongest nearby card edge.

    Keep only if it lowers corner error on real val.
    """
    raise NotImplementedError("Execution Plan Step 20 (optional refinement)")


def compute_homography(corners: Corners, width: int, height: int) -> np.ndarray:
    """3x3 matrix mapping the photo's card corners to a width x height rectangle."""
    raise NotImplementedError("Execution Plan Step 20: cv2.getPerspectiveTransform")


def warp_card(image: np.ndarray, homography: np.ndarray, width: int, height: int) -> np.ndarray:
    """Flatten the card with cv2.warpPerspective (INTER_CUBIC)."""
    raise NotImplementedError("Execution Plan Step 20: cv2.warpPerspective")


def box_to_original(box: Box, homography: np.ndarray) -> np.ndarray:
    """Map a box on the flat card back to a 4-point polygon in the original photo.

    Used to crop the barcode at full resolution (Execution Plan Step 22).
    """
    raise NotImplementedError("Execution Plan Step 22: inverse homography")


def crop_polygon(image: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Cut a straightened crop of a 4-point polygon from the original photo."""
    raise NotImplementedError("Execution Plan Step 22")
