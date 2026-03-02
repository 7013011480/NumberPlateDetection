"""
main.py
───────
FastAPI application entrypoint for the ALPR service.

Endpoints
─────────
  GET  /health   → liveness probe; reports whether models are loaded
  POST /detect   → accepts multipart image upload; runs full ALPR pipeline

Startup lifecycle
─────────────────
  On first request (or app startup event) the YOLO model and EasyOCR Reader
  are initialised. Both are singletons — they load once and are reused for
  every subsequent request.

Full pipeline (per request)
───────────────────────────
  decode image bytes
       ↓
  preprocess (CLAHE → denoise → unsharp mask)
       ↓
  YOLO detect (returns bounding boxes)
       ↓
  perspective correction (deskew the plate crop)
       ↓
  EasyOCR (extract raw text from corrected crop)
       ↓
  post-process (normalise + character fixes + regex)
       ↓
  return DetectionResponse JSON
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import sys

# ── Local imports ──────────────────────────────────────────────────────────────
from app.models.schemas import DetectionResponse, BoundingBox, HealthResponse
from app.utils.image_utils import read_upload_bytes, decode_image_bytes
from app.pipeline.preprocessor import preprocess_image
from app.pipeline.detector import get_detector
from app.pipeline.perspective import correct_perspective
from app.pipeline.ocr import get_ocr_reader, extract_text
from app.pipeline.postprocessor import postprocess_plate_text

# ── Logging configuration ─────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
)


# ── Application lifespan (model warm-up) ──────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load both ML models during startup so the first real request is fast.
    Failures here will prevent the server from starting — desired behaviour.
    """
    logger.info("=== ALPR Service starting up ===")
    try:
        get_detector()    # Load YOLOv8
        get_ocr_reader()  # Load EasyOCR
        logger.info("=== All models loaded. Ready to serve. ===")
    except Exception as exc:
        logger.error(f"Model load failed: {exc}")
        raise

    yield  # ← Server is alive here

    logger.info("=== ALPR Service shutting down ===")


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ALPR — Automatic Licence Plate Recognition Service",
    description=(
        "Detects and reads vehicle licence plates from images. "
        "Handles blurry, low-light, multi-angle, and multi-coloured plates."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins in development; tighten in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness / readiness probe",
    tags=["Utility"],
)
async def health_check() -> HealthResponse:
    """Returns service status and whether ML models are loaded."""
    from app.pipeline.detector import _detector_instance
    from app.pipeline.ocr import _reader_instance

    models_loaded = (_detector_instance is not None) and (_reader_instance is not None)
    return HealthResponse(status="ok", models_loaded=models_loaded)


@app.post(
    "/detect",
    response_model=DetectionResponse,
    summary="Detect and read a licence plate from an uploaded image",
    tags=["ALPR"],
    responses={
        200: {"description": "Plate successfully detected and read"},
        400: {"description": "Invalid image file"},
        422: {"description": "No licence plate detected in the image"},
        500: {"description": "Internal pipeline error"},
    },
)
async def detect_plate(
    file: UploadFile = File(..., description="Vehicle image (JPEG, PNG, WebP, BMP, TIFF)"),
) -> DetectionResponse:
    """
    Run the full ALPR pipeline on the uploaded image and return plate text.

    **Pipeline steps:**
    1. Validate and decode the uploaded image.
    2. Apply preprocessing (CLAHE, denoising, unsharp masking).
    3. Run YOLOv8 detection to locate the licence plate region.
    4. Apply perspective correction if the plate is skewed.
    5. Extract text with EasyOCR.
    6. Post-process the text (character corrections + regex validation).
    """
    # ── 1. Decode image ────────────────────────────────────────────────────────
    raw_bytes = await read_upload_bytes(file)
    colour_bgr = decode_image_bytes(raw_bytes)
    logger.info(f"Image received: shape={colour_bgr.shape}, file='{file.filename}'")

    # ── 2. Preprocessing ───────────────────────────────────────────────────────
    try:
        enhanced_colour, enhanced_gray, preprocessing_steps = preprocess_image(colour_bgr)
    except Exception as exc:
        logger.exception("Preprocessing failed")
        raise HTTPException(status_code=500, detail=f"Preprocessing error: {exc}")

    # ── 3. YOLO Detection ──────────────────────────────────────────────────────
    try:
        detector = get_detector()
        detections = detector.detect(enhanced_colour)
    except Exception as exc:
        logger.exception("YOLO detection failed")
        raise HTTPException(status_code=500, detail=f"Detection error: {exc}")

    if not detections:
        raise HTTPException(
            status_code=422,
            detail="No licence plate or vehicle detected in the provided image.",
        )

    # Use the highest-confidence detection
    best = detections[0]
    bbox = BoundingBox(x1=best["x1"], y1=best["y1"], x2=best["x2"], y2=best["y2"])

    # ── 4. Perspective Correction ──────────────────────────────────────────────
    try:
        plate_crop, perspective_corrected = correct_perspective(enhanced_colour, best)
    except Exception as exc:
        logger.exception("Perspective correction failed — falling back to raw crop")
        # Non-fatal: fall back to simple crop
        y1, y2 = max(0, best["y1"]), min(enhanced_colour.shape[0], best["y2"])
        x1, x2 = max(0, best["x1"]), min(enhanced_colour.shape[1], best["x2"])
        plate_crop = enhanced_colour[y1:y2, x1:x2]
        perspective_corrected = False

    if plate_crop.size == 0:
        raise HTTPException(
            status_code=422,
            detail="Detected bounding box produced an empty crop. Check image quality.",
        )

    # ── 5. OCR ─────────────────────────────────────────────────────────────────
    try:
        reader = get_ocr_reader()
        raw_text, ocr_confidence = extract_text(reader, plate_crop)
    except Exception as exc:
        logger.exception("OCR failed")
        raise HTTPException(status_code=500, detail=f"OCR error: {exc}")

    if not raw_text:
        raise HTTPException(
            status_code=422,
            detail="OCR could not extract any text from the detected plate region.",
        )

    # ── 6. Post-processing ─────────────────────────────────────────────────────
    post_result = postprocess_plate_text(raw_text)

    logger.info(
        f"Pipeline complete | plate='{post_result.plate_text}' "
        f"ocr_conf={ocr_confidence:.2f} det_conf={best['confidence']:.2f}"
    )

    return DetectionResponse(
        plate_text=post_result.plate_text,
        raw_ocr_text=raw_text,
        confidence=round(ocr_confidence, 4),
        bounding_box=bbox,
        preprocessing_steps=preprocessing_steps,
        perspective_corrected=perspective_corrected,
        detection_confidence=round(best["confidence"], 4),
        matched_regex=post_result.matched_regex,
    )
