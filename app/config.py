"""
config.py
─────────
Centralised application configuration.

All values are read from environment variables (or a .env file).
Override any setting without touching code:

    export YOLO_MODEL_PATH=/weights/my_custom_alpr.pt
    uvicorn app.main:app --reload
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Tuple


class Settings(BaseSettings):
    # ── YOLO Detection ────────────────────────────────────────────────────────
    # Path to YOLO weights.
    # Default  : "yolov8n.pt"  → downloaded automatically from Ultralytics hub.
    # Swap to  : path of a custom license-plate YOLO model for best accuracy.
    YOLO_MODEL_PATH: str = Field(default="weights/license_plate_detector.pt", description="Path to YOLO weights file")

    # Class names the YOLO model uses for license plates.
    # • Default yolov8n.pt → general COCO classes (no dedicated plate class).
    #   Use vehicle classes as region-of-interest proxies in this mode.
    # • Custom ALPR model → set this to ["license_plate"] or whatever your model uses.
    YOLO_PLATE_CLASSES: list[str] = Field(
        default=["license_plate"],
        description="YOLO class names to treat as license plates",
    )

    # Minimum detection confidence (0–1). Lower → more detections, more false positives.
    YOLO_CONF_THRESHOLD: float = Field(default=0.35, ge=0.0, le=1.0)

    # ── OCR ───────────────────────────────────────────────────────────────────
    # EasyOCR language codes. Add more as needed, e.g. ["en", "hi"] for Hindi plates.
    OCR_LANGUAGES: list[str] = Field(default=["en"])

    # Minimum OCR character confidence to include in final result.
    OCR_MIN_CHAR_CONFIDENCE: float = Field(default=0.3, ge=0.0, le=1.0)

    # Whether to run EasyOCR on GPU (requires CUDA & compatible torch).
    OCR_USE_GPU: bool = Field(default=False)

    # ── Preprocessing ─────────────────────────────────────────────────────────
    # CLAHE clip limit — higher = more contrast boost (use 2.0–4.0 for dark images)
    CLAHE_CLIP_LIMIT: float = Field(default=3.0)
    # Stored as "W,H" string so .env parsing is reliable across pydantic-settings versions.
    # Use the `clahe_tile_grid` property to get the parsed (int, int) tuple.
    CLAHE_TILE_GRID_SIZE: str = Field(default="8,8")

    # Unsharp mask kernel size (must be odd)
    UNSHARP_KERNEL_SIZE: int = Field(default=5)
    # Unsharp mask strength (1.5 = moderate sharpening)
    UNSHARP_STRENGTH: float = Field(default=1.5)

    @property
    def clahe_tile_grid(self) -> Tuple[int, int]:
        """Parse CLAHE_TILE_GRID_SIZE ('8,8' or '(8,8)') into a (width, height) tuple."""
        raw = self.CLAHE_TILE_GRID_SIZE.strip().strip("()")
        parts = [int(x.strip()) for x in raw.split(",")]
        return (parts[0], parts[1])

    # ── Perspective Correction ────────────────────────────────────────────────
    # Minimum skew angle (degrees) before perspective correction is applied.
    PERSPECTIVE_SKEW_THRESHOLD_DEG: float = Field(default=5.0)

    # ── API Safety Limits ─────────────────────────────────────────────────────
    MAX_IMAGE_SIZE_MB: float = Field(default=10.0)
    ALLOWED_MIME_TYPES: list[str] = Field(
        default=["image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"]
    )

    # ── Post-processing ───────────────────────────────────────────────────────
    # Regex pattern for a valid plate. Set to "" to skip regex validation.
    # Default covers common Indian state codes format, e.g. MH12AB1234
    PLATE_REGEX_PATTERN: str = Field(
        default=r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}$",
        description="Regex used to validate / normalise extracted plate text",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


# Singleton — import `settings` everywhere instead of instantiating Settings().
settings = Settings()
