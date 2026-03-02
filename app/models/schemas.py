"""
schemas.py
──────────
Pydantic models for request validation and API response serialisation.
"""

from pydantic import BaseModel, Field
from typing import Optional


class BoundingBox(BaseModel):
    """Pixel coordinates of the detected plate within the original image."""
    x1: int = Field(..., description="Left edge (pixels)")
    y1: int = Field(..., description="Top edge (pixels)")
    x2: int = Field(..., description="Right edge (pixels)")
    y2: int = Field(..., description="Bottom edge (pixels)")


class DetectionResponse(BaseModel):
    """
    Full result returned by POST /detect.

    Fields
    ------
    plate_text          : Cleaned, post-processed plate string (e.g. "MH12AB1234")
    raw_ocr_text        : Raw text before character-swap post-processing
    confidence          : Combined OCR confidence [0, 1]
    bounding_box        : Plate location in the original image
    preprocessing_steps : List of preprocessing operations applied
    perspective_corrected: Whether a perspective warp was applied
    detection_confidence: YOLO detection confidence [0, 1]
    """

    plate_text: str = Field(..., description="Post-processed licence plate text")
    raw_ocr_text: str = Field(..., description="OCR output before post-processing")
    confidence: float = Field(..., ge=0.0, le=1.0, description="OCR confidence score")
    bounding_box: BoundingBox
    preprocessing_steps: list[str] = Field(
        default_factory=list,
        description="CV operations applied (e.g. clahe, denoise, unsharp_mask)",
    )
    perspective_corrected: bool = Field(
        default=False,
        description="True if a perspective warp was applied to flatten the plate",
    )
    detection_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="YOLO detection confidence"
    )
    matched_regex: Optional[bool] = Field(
        default=None,
        description="True if plate_text matched the configured regex pattern",
    )


class HealthResponse(BaseModel):
    status: str = "ok"
    models_loaded: bool
