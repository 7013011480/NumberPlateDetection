"""
perspective.py
──────────────
Perspective correction for skewed / angled licence plates.

Pipeline
────────
1. Crop the detected plate region from the image.
2. Threshold & find contours to locate the exact plate boundary within the crop.
3. Fit a minimum-area rotated rectangle (minAreaRect) to the largest contour.
4. If the rectangle's skew angle exceeds the configured threshold, compute a
   perspective transform matrix and warp the crop to a flat, axis-aligned view.
5. Return the corrected crop along with a flag indicating whether a warp was done.

Usage
-----
    from app.pipeline.perspective import correct_perspective
    corrected, was_warped = correct_perspective(full_image, bbox_dict)
"""

import cv2
import numpy as np
from loguru import logger

from app.config import settings


def _order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order four corner points in the order: top-left, top-right,
    bottom-right, bottom-left — required by getPerspectiveTransform.

    Args:
        pts: (4, 2) array of corner points.

    Returns:
        (4, 2) array in TL, TR, BR, BL order.
    """
    rect = np.zeros((4, 2), dtype="float32")
    # Top-left has the smallest sum; bottom-right has the largest
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    # Top-right has the smallest difference; bottom-left has the largest
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Apply a four-point perspective warp to straighten a quadrilateral region.

    Args:
        image: Source image (H × W × C or H × W).
        pts  : (4, 2) ordered corner points (TL, TR, BR, BL).

    Returns:
        Warped, axis-aligned image of the region.
    """
    (tl, tr, br, bl) = pts

    # Compute output width = max of top/bottom horizontal distances
    width_top = np.linalg.norm(tr - tl)
    width_bot = np.linalg.norm(br - bl)
    max_width = max(int(width_top), int(width_bot))

    # Compute output height = max of left/right vertical distances
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_height = max(int(height_left), int(height_right))

    # Destination rectangle (flat, forward-facing)
    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(image, M, (max_width, max_height))
    return warped


def correct_perspective(
    image: np.ndarray,
    bbox: dict,
) -> tuple[np.ndarray, bool]:
    """
    Crop the plate from `image` using `bbox`, then deskew it if needed.

    Args:
        image : Full BGR image (as returned by the preprocessor).
        bbox  : Detection dict with keys x1, y1, x2, y2.

    Returns:
        crop           : Best-quality plate crop (deskewed or raw).
        was_corrected  : True if a perspective transform was applied.
    """
    h_img, w_img = image.shape[:2]

    # Clamp bounding box to image dimensions
    x1 = max(0, bbox["x1"])
    y1 = max(0, bbox["y1"])
    x2 = min(w_img, bbox["x2"])
    y2 = min(h_img, bbox["y2"])

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        logger.warning("Empty crop after bbox clamping — returning raw bbox region.")
        return crop, False

    # ── Step 2: Find the dominant contour within the crop ─────────────────────
    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop.copy()

    # Adaptive threshold handles both light and dark plate backgrounds
    binary = cv2.adaptiveThreshold(
        gray_crop, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15, C=5,
    )

    # Morphological closing to connect nearby text blobs
    # Scale kernel size based on crop dimensions
    h_crop, w_crop = crop.shape[:2]
    kw = max(5, int(w_crop * 0.03)) 
    kh = max(2, int(h_crop * 0.02))
    kw = min(kw, 30)
    kh = min(kh, 10)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        logger.debug("No contours found in crop — skipping perspective correction.")
        return crop, False

    # Pick the largest contour by area (most likely the plate body)
    largest = max(contours, key=cv2.contourArea)

    # ── Step 3: Fit rotated rectangle and measure skew ────────────────────────
    rect = cv2.minAreaRect(largest)
    angle = rect[2]  # -90 ≤ angle ≤ 0 (OpenCV convention)

    # Convert to an intuitive skew angle in degrees
    if angle < -45:
        angle = 90 + angle  # Flip for near-vertical rectangles

    logger.debug(f"Plate skew angle: {angle:.1f}°")

    if abs(angle) < settings.PERSPECTIVE_SKEW_THRESHOLD_DEG:
        logger.info("Plate skew within threshold — no perspective correction needed.")
        return crop, False

    # ── Step 4: Compute and apply perspective warp ────────────────────────────
    box_pts = cv2.boxPoints(rect)  # Four corners of the rotated rect
    box_pts = np.array(box_pts, dtype="float32")
    ordered = _order_points(box_pts)

    corrected = _four_point_transform(crop, ordered)
    logger.info(f"Applied perspective correction (skew was {angle:.1f}°).")
    return corrected, True
