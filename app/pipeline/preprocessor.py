"""
preprocessor.py
───────────────
Image pre-processing pipeline to handle poor-quality inputs:
  • Dark / low-light images  → CLAHE contrast enhancement
  • Sensor noise            → Non-local means denoising
  • Camera blur             → Unsharp masking (frequency-domain sharpening)

Usage
-----
    from app.pipeline.preprocessor import preprocess_image
    colour_out, gray_out, steps = preprocess_image(colour_bgr_array)
"""

import cv2
import numpy as np
from loguru import logger
from app.config import settings


def _apply_clahe(gray: np.ndarray) -> np.ndarray:
    """
    CLAHE — Contrast Limited Adaptive Histogram Equalization.

    Divides the image into small tiles and equalises each tile independently,
    then clips the contrast to avoid amplifying noise in homogeneous regions.
    This is the single most effective fix for dark / underexposed images.

    Args:
        gray: Single-channel uint8 grayscale image.

    Returns:
        Contrast-enhanced grayscale image (same dtype/shape).
    """
    clahe = cv2.createCLAHE(
        clipLimit=settings.CLAHE_CLIP_LIMIT,
        tileGridSize=settings.clahe_tile_grid,
    )
    return clahe.apply(gray)


def _denoise(gray: np.ndarray) -> np.ndarray:
    """
    Non-local means denoising.

    Better than simple Gaussian blur because it preserves edges by averaging
    only pixels with similar neighbourhoods, not just spatially close ones.
    Crucial for removing sensor noise in dark / high-ISO images.

    Args:
        gray: Grayscale image (uint8).

    Returns:
        Denoised grayscale image.
    """
    # h=10  : filter strength for luma (higher = more smoothing, more detail loss)
    # templateWindowSize=7, searchWindowSize=21 are standard defaults
    return cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)


def _unsharp_mask(image: np.ndarray, kernel_size: int, strength: float) -> np.ndarray:
    """
    Unsharp masking to recover edge sharpness lost to camera blur.

    Algorithm:
        sharpened = original + strength * (original − blurred)
                  = (1 + strength) * original − strength * blurred

    The blurred version acts as a low-pass filter; subtracting it from the
    original amplifies high-frequency (edge) content.

    Args:
        image      : Grayscale or colour image (uint8).
        kernel_size: Gaussian blur kernel size (must be odd, e.g. 5).
        strength   : Sharpening strength multiplier (1.5 = moderate).

    Returns:
        Sharpened image (same dtype/shape).
    """
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=0)
    sharpened = cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)
    return sharpened


def preprocess_image(
    colour_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Run the full preprocessing pipeline on a BGR colour image.

    Pipeline order
    ──────────────
    1. Convert to grayscale            (luma channel only)
    2. CLAHE                           (fix dark / low-light)
    3. Non-local means denoising       (remove sensor noise)
    4. Unsharp masking (grayscale)     (sharpen blurry text)
    5. Apply sharpening to colour img  (YOLO works better on colour)

    Args:
        colour_bgr: Raw BGR image as a numpy array (H × W × 3, uint8).

    Returns:
        enhanced_colour : Colour image after sharpening (for YOLO detection).
        enhanced_gray   : Grayscale image after all steps   (for OCR).
        steps_applied   : List of step names that were run (for API response).
    """
    steps: list[str] = []

    # 1. Grayscale conversion
    gray = cv2.cvtColor(colour_bgr, cv2.COLOR_BGR2GRAY)
    logger.debug("Preprocessing: converted to grayscale")

    # 2. CLAHE — contrast enhancement for dark images
    gray = _apply_clahe(gray)
    steps.append("clahe")
    logger.debug("Preprocessing: CLAHE applied")

    # 3. Denoising — remove camera / sensor noise
    gray = _denoise(gray)
    steps.append("denoise")
    logger.debug("Preprocessing: non-local means denoising applied")

    # 4. Unsharp masking on grayscale — sharpen text edges
    kernel = settings.UNSHARP_KERNEL_SIZE
    if kernel % 2 == 0:
        kernel += 1  # Enforce odd kernel size (required by GaussianBlur)
    gray = _unsharp_mask(gray, kernel_size=kernel, strength=settings.UNSHARP_STRENGTH)
    steps.append("unsharp_mask")
    logger.debug("Preprocessing: unsharp mask applied")

    # 5. Apply the same sharpening to the colour image for YOLO
    enhanced_colour = _unsharp_mask(colour_bgr, kernel_size=kernel, strength=settings.UNSHARP_STRENGTH)

    logger.info(f"Preprocessing complete. Steps: {steps}")
    return enhanced_colour, gray, steps
