"""
ocr.py
──────
EasyOCR-based text extraction for licence plate crops.

Why EasyOCR over Tesseract?
  • Tesseract relies on traditional CV heuristics; it degrades sharply on blurry
    or low-resolution text.
  • EasyOCR uses a two-stage deep learning pipeline (CRAFT for text detection,
    ResNet+LSTM for recognition), which is far more robust to noise, blur, and
    font variation found on real-world licence plates.

Singleton pattern
  Building the easyocr.Reader object is expensive (~2–3 seconds on first call
  because it loads PyTorch models). We load it once at startup and reuse it.

Usage
-----
    from app.pipeline.ocr import get_ocr_reader, extract_text
    reader = get_ocr_reader()
    text, confidence = extract_text(reader, plate_crop_array)
"""

from __future__ import annotations

import numpy as np
import easyocr
from loguru import logger
from typing import Optional

from app.config import settings

# ── Singleton ──────────────────────────────────────────────────────────────────
_reader_instance: Optional[easyocr.Reader] = None


def get_ocr_reader() -> easyocr.Reader:
    """
    Return the process-wide EasyOCR Reader singleton.

    The Reader is initialised with GPU support enabled/disabled via
    `settings.OCR_USE_GPU`. Subsequent calls return the same object instantly.
    """
    global _reader_instance
    if _reader_instance is None:
        logger.info(
            f"Initialising EasyOCR Reader. Languages: {settings.OCR_LANGUAGES}, "
            f"GPU: {settings.OCR_USE_GPU}"
        )
        _reader_instance = easyocr.Reader(
            lang_list=settings.OCR_LANGUAGES,
            gpu=settings.OCR_USE_GPU,
            # model_storage_directory — defaults to ~/.EasyOCR (first run downloads models)
        )
        logger.info("EasyOCR Reader ready.")
    return _reader_instance


def _scale_up_if_small(image: np.ndarray, min_height: int = 64) -> np.ndarray:
    """
    Upscale the plate crop if it is too small for reliable OCR.

    Very small crops (< 64 px tall) cause the LSTM to miss characters.
    Bicubic interpolation preserves edge sharpness better than bilinear.

    Args:
        image     : Grayscale or colour crop.
        min_height: Minimum height in pixels before upscaling.

    Returns:
        Optionally upscaled image.
    """
    import cv2

    h, w = image.shape[:2]
    if h < min_height:
        scale = min_height / h
        new_w = max(1, int(w * scale))
        image = cv2.resize(image, (new_w, min_height), interpolation=cv2.INTER_CUBIC)
        logger.debug(f"Upscaled plate crop from ({w}×{h}) to ({new_w}×{min_height})")
    return image


def extract_text(
    reader: easyocr.Reader,
    plate_crop: np.ndarray,
) -> tuple[str, float]:
    """
    Run EasyOCR on the plate crop and return the recognised text + confidence.

    Strategy
    ────────
    1. Upscale the crop if it is too small.
    2. Run reader.readtext() — returns a list of (bbox, text, conf) tuples.
    3. Filter results below OCR_MIN_CHAR_CONFIDENCE.
    4. If a single high-confidence result dominates, use it.
       Otherwise concatenate all results in reading order (left→right, top→bottom).

    Args:
        reader    : Singleton EasyOCR Reader.
        plate_crop: Numpy array of the (possibly perspective-corrected) plate.

    Returns:
        text       : Concatenated recognised text string (may be empty).
        confidence : Average confidence of accepted results.
    """
    crop = _scale_up_if_small(plate_crop)

    # EasyOCR accepts numpy array or PIL Image.
    # detail=1 → returns bbox + text + confidence.
    # paragraph=False → keeps separate text regions (better for multi-part plates).
    # allowlist → restrict to alphanumeric chars common on number plates.
    PLATE_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    raw_results = reader.readtext(
        crop,
        detail=1,
        paragraph=False,
        allowlist=PLATE_ALLOWLIST,
        beamWidth=5,
        batch_size=1,
    )
    logger.debug(f"EasyOCR raw results: {raw_results}")

    if not raw_results:
        logger.warning("EasyOCR returned no results for this crop.")
        return "", 0.0

    # Filter by minimum confidence
    accepted = [
        (text, conf)
        for _, text, conf in raw_results
        if conf >= settings.OCR_MIN_CHAR_CONFIDENCE
    ]

    if not accepted:
        logger.warning(
            f"All OCR results below confidence threshold ({settings.OCR_MIN_CHAR_CONFIDENCE}). "
            "Using best available result."
        )
        # Fall back to best result regardless of threshold
        _, best_text, best_conf = max(raw_results, key=lambda r: r[2])
        return best_text.strip(), best_conf

    # Concatenate accepted tokens and average their confidence
    combined_text = " ".join(t for t, _ in accepted).strip()
    avg_conf = sum(c for _, c in accepted) / len(accepted)

    logger.info(f"OCR result: '{combined_text}' (confidence: {avg_conf:.2f})")
    return combined_text, avg_conf
