"""
image_utils.py
──────────────
Shared helper utilities for image encoding/decoding and validation.

Functions
─────────
• decode_image_bytes   : bytes → OpenCV BGR numpy array
• validate_image_upload: checks MIME type and byte size limits
• array_to_base64_jpeg : numpy array → base64 string (for optional response embedding)
"""

import io
import base64
from typing import BinaryIO

import cv2
import numpy as np
from loguru import logger
from fastapi import HTTPException, UploadFile

from app.config import settings


async def read_upload_bytes(file: UploadFile) -> bytes:
    """
    Read all bytes from an UploadFile and validate MIME type and size.

    Args:
        file: FastAPI UploadFile object from the multipart form.

    Returns:
        Raw image bytes.

    Raises:
        HTTPException 400: if MIME type is not allowed or file exceeds max size.
    """
    # Validate content type
    content_type = file.content_type or ""
    if content_type not in settings.ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported image type '{content_type}'. "
                f"Allowed: {settings.ALLOWED_MIME_TYPES}"
            ),
        )

    raw = await file.read()

    # Validate size
    max_bytes = int(settings.MAX_IMAGE_SIZE_MB * 1024 * 1024)
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Image too large ({len(raw) / 1024 / 1024:.1f} MB). "
                f"Max allowed: {settings.MAX_IMAGE_SIZE_MB} MB"
            ),
        )

    return raw


def decode_image_bytes(raw: bytes) -> np.ndarray:
    """
    Decode raw image bytes into an OpenCV BGR numpy array.

    Supports JPEG, PNG, WebP, BMP, TIFF — anything OpenCV/imdecode handles.

    Args:
        raw: Raw file bytes.

    Returns:
        BGR image array (H × W × 3, uint8).

    Raises:
        HTTPException 400: if the bytes cannot be decoded as a valid image.
    """
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if image is None:
        logger.error("cv2.imdecode returned None — likely corrupt/invalid image data.")
        raise HTTPException(
            status_code=400,
            detail="Could not decode image. Ensure the file is a valid image.",
        )

    logger.debug(f"Decoded image shape: {image.shape}")
    return image


def array_to_base64_jpeg(image: np.ndarray, quality: int = 85) -> str:
    """
    Encode a numpy image array to a base64-encoded JPEG string.

    Useful for embedding a cropped plate preview in the API response.

    Args:
        image  : BGR or grayscale numpy array.
        quality: JPEG quality [0–100].

    Returns:
        Base64-encoded JPEG string (without the data URI prefix).
    """
    success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        logger.warning("Failed to encode image to JPEG.")
        return ""
    return base64.b64encode(buffer.tobytes()).decode("utf-8")
