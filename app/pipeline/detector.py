"""
detector.py
───────────
YOLOv8 licence plate detection module.

Key design decisions
────────────────────
• Singleton model: loaded ONCE at startup to avoid 500 ms reload per request.
• Swappable weights: change YOLO_MODEL_PATH in config.py (or env var) to swap
  in a custom ALPR model — no code changes required.
• Class filtering: tries to find "license_plate" class first; if the model
  doesn't have that class (e.g., default yolov8n.pt), falls back to vehicle
  classes ("car", "truck", "bus", "motorcycle") to crop a region of interest,
  then applies OpenCV morphology-based plate localisation within that crop.
• Results are sorted by confidence (highest first).

Usage
-----
    from app.pipeline.detector import get_detector
    detector = get_detector()
    boxes = detector.detect(colour_bgr_image)
    # boxes: list of {"x1", "y1", "x2", "y2", "confidence", "class_name"}
"""

from __future__ import annotations

import cv2
import numpy as np
from loguru import logger
from typing import Optional

from app.config import settings

# ── Type alias ────────────────────────────────────────────────────────────────
DetectionBox = dict  # {"x1": int, "y1": int, "x2": int, "y2": int,
                     #  "confidence": float, "class_name": str}

# COCO vehicle classes present in default yolov8n.pt — used as fallback when
# the model does not expose a "license_plate" class.
_VEHICLE_FALLBACK_CLASSES = {"car", "truck", "bus", "motorcycle"}


def _find_plate_in_crop(
    full_image: np.ndarray,
    veh_x1: int,
    veh_y1: int,
    veh_x2: int,
    veh_y2: int,
    lenient: bool = False,
) -> Optional[tuple[int, int, int, int]]:
    """
    Locate the licence plate within a vehicle bounding box using morphological
    OpenCV analysis.

    Strategy
    ────────
    1. Convert vehicle crop to grayscale.
    2. Apply Sobel edge detection to highlight text edges.
    3. Threshold + morphological close to connect character blobs.
    4. Find rectangles with plate-like aspect ratios (2:1 – 7:1 width:height).
    5. Return the best candidate's coordinates in the *full image* space,
       or None if no good candidate is found.

    Args:
        full_image : The full BGR image.
        veh_x1/y1/x2/y2: Vehicle bounding box in full-image coordinates.

    Returns:
        (x1, y1, x2, y2) in full-image coordinates, or None.
    """
    ih, iw = full_image.shape[:2]
    # Clamp vehicle box to image bounds
    vx1 = max(0, veh_x1)
    vy1 = max(0, veh_y1)
    vx2 = min(iw, veh_x2)
    vy2 = min(ih, veh_y2)

    crop = full_image[vy1:vy2, vx1:vx2]
    if crop.size == 0:
        return None

    ch, cw = crop.shape[:2]

    # ── Gray + edge detection ────────────────────────────────────────────────
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Blur slightly to reduce noise before edge detection
    blur = cv2.bilateralFilter(gray, 9, 75, 75)

    # Sobel-based edge magnitude
    sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    edges = cv2.magnitude(sobelx, sobely)
    edges = np.uint8(np.clip(edges, 0, 255))

    # Otsu threshold on edges
    _, thresh = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological close to merge character blobs.
    # Dynamically scale kernel size based on crop dimensions to handle different car scales.
    # (full car vs part-of-car close-up).
    dyn_kw = max(15, int(cw * 0.05)) if not lenient else max(25, int(cw * 0.08))
    dyn_kh = max(3, int(ch * 0.02)) if not lenient else max(5, int(ch * 0.03))
    
    # Cap sizes to avoid massive kernels on ultra-high-res images
    kw = min(dyn_kw, 80)
    kh = min(dyn_kh, 20)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # ── Contour analysis ────────────────────────────────────────────────────
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best: Optional[tuple[int, int, int, int]] = None
    best_area = 0

    for cnt in contours:
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        
        # Compute real object dimensions using minAreaRect to handle tilted plates
        # (an upright bounding box over a tilted plate has a misleading aspect ratio).
        rect = cv2.minAreaRect(cnt)
        _, (rect_w, rect_h), _ = rect
        true_w = max(rect_w, rect_h)
        true_h = min(rect_w, rect_h)

        if true_h == 0:
            continue

        # Minimum size filter
        if true_w < cw * (0.05 if lenient else 0.10) or true_h < 10:
            continue

        # Aspect ratio filter based on real rotated dimensions: plates are wide
        real_aspect = true_w / true_h
        min_asp = 1.2 if lenient else 1.5
        max_asp = 10.0 if lenient else 8.0
        if not (min_asp <= real_aspect <= max_asp):
            continue

        # Height relative to crop bounds (we still care about bounding box height relative to image)
        # However, for tilted plates, the upright `rh` will be huge (e.g., 200px for a 40px high plate).
        # We must filter based on the *true* object height.
        max_h_frac = 0.80 if lenient else 0.35
        if true_h > ch * max_h_frac:
            continue

        area = rw * rh
        if area > best_area:
            best_area = area
            best = (rx, ry, rw, rh)

    if best is None:
        return None

    rx, ry, rw, rh = best
    # Add a small padding
    pad_x = int(rw * 0.05)
    pad_y = int(rh * 0.10)
    px1 = max(0, rx - pad_x) + vx1
    py1 = max(0, ry - pad_y) + vy1
    px2 = min(iw, rx + rw + pad_x + vx1)
    py2 = min(ih, ry + rh + pad_y + vy1)

    logger.info(
        f"OpenCV plate localisation found candidate at "
        f"({px1},{py1},{px2},{py2}) within vehicle crop"
    )
    return px1, py1, px2, py2


class PlateDetector:
    """
    Wraps an Ultralytics YOLO model and exposes a `detect()` method that
    filters results to licence-plate (or vehicle) bounding boxes.

    When the model has no dedicated license_plate class, detects vehicles
    and then applies OpenCV morphological plate localisation within each
    vehicle crop to return tighter, plate-level bounding boxes.

    Parameters
    ----------
    model_path : Path to YOLO .pt weights file.
    conf       : Minimum detection confidence threshold.
    """

    def __init__(self, model_path: str, conf: float) -> None:
        # Import inside class so the module can be imported without ultralytics
        # installed (useful for testing stubs).
        from ultralytics import YOLO  # type: ignore

        logger.info(f"Loading YOLO model from: {model_path}")
        self._model = YOLO(model_path)
        self._conf = conf

        # Build a set of class names the loaded model knows about.
        self._model_classes: dict[int, str] = self._model.names  # {id: name}
        logger.info(f"YOLO model loaded. Classes available: {list(self._model_classes.values())}")

        # Determine which class IDs to filter for.
        self._plate_class_ids, self._is_vehicle_fallback = self._resolve_target_class_ids()

    # ── Private helpers ────────────────────────────────────────────────────────

    def _resolve_target_class_ids(self) -> tuple[Optional[set[int]], bool]:
        """
        Match the configured YOLO_PLATE_CLASSES against what the model knows.

        Returns
        -------
        (class_ids, is_vehicle_fallback)
          class_ids         : Set of YOLO class IDs to keep, or None for all.
          is_vehicle_fallback : True if we're using vehicle ROI + CV plate localisation.
        """
        target_names = {n.lower() for n in settings.YOLO_PLATE_CLASSES}
        model_names_lower = {v.lower(): k for k, v in self._model_classes.items()}

        plate_ids = {model_names_lower[n] for n in target_names if n in model_names_lower}

        if plate_ids:
            logger.info(f"Using dedicated plate class IDs: {plate_ids}")
            return plate_ids, False

        # Fallback: vehicle bounding boxes + OpenCV plate localisation
        vehicle_ids = {
            model_names_lower[n]
            for n in _VEHICLE_FALLBACK_CLASSES
            if n in model_names_lower
        }
        if vehicle_ids:
            logger.warning(
                "No dedicated license_plate class found in model. Using vehicle "
                f"classes {_VEHICLE_FALLBACK_CLASSES} as ROI + OpenCV plate localisation."
            )
            return vehicle_ids, True

        # Accept everything — last resort
        logger.warning("No matching classes found. Returning all detections.")
        return None, False

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, colour_bgr: np.ndarray) -> list[DetectionBox]:
        """
        Run YOLO inference and return licence plate bounding boxes.

        When using the generic yolov8n.pt vehicle fallback, each vehicle ROI
        is further processed by OpenCV morphology to localise the plate region
        more precisely before returning.

        Args:
            colour_bgr: BGR image as numpy array (H × W × 3, uint8).

        Returns:
            List of detection dicts sorted by confidence (highest first).
            Each dict has keys: x1, y1, x2, y2, confidence, class_name.
        """
        results = self._model(colour_bgr, conf=self._conf, verbose=False)
        boxes: list[DetectionBox] = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                conf = float(box.conf[0])

                # Filter by target classes (None = accept all)
                if self._plate_class_ids is not None and class_id not in self._plate_class_ids:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                class_name = self._model_classes.get(class_id, "unknown")

                if self._is_vehicle_fallback:
                    # ── OpenCV plate localisation within vehicle crop ──────
                    plate_coords = _find_plate_in_crop(colour_bgr, x1, y1, x2, y2)
                    # Discard candidates that are too tiny to be a real plate
                    if plate_coords is not None:
                        px1, py1, px2, py2 = plate_coords
                        if (px2 - px1) < 30 or (py2 - py1) < 25:
                            logger.warning(
                                f"CV candidate ({px1},{py1},{px2},{py2}) too small to be a plate. Discarding."
                            )
                            plate_coords = None
                    if plate_coords is not None:
                        px1, py1, px2, py2 = plate_coords
                        boxes.append(
                            {
                                "x1": px1,
                                "y1": py1,
                                "x2": px2,
                                "y2": py2,
                                "confidence": conf,
                                "class_name": "license_plate(cv)",
                            }
                        )
                        logger.debug(
                            f"Vehicle {class_name} conf={conf:.2f}: plate localised at "
                            f"({px1},{py1},{px2},{py2})"
                        )
                    else:
                        # CV localisation failed — fall back to lower-third of vehicle crop
                        # (plates are normally near the bottom of the vehicle)
                        h_third = (y2 - y1) // 3
                        fb_y1 = y1 + (2 * h_third)
                        boxes.append(
                            {
                                "x1": x1,
                                "y1": fb_y1,
                                "x2": x2,
                                "y2": y2,
                                "confidence": conf * 0.5,  # penalise uncertain crops
                                "class_name": "vehicle_lower_third",
                            }
                        )
                        logger.warning(
                            f"OpenCV plate localisation failed for {class_name} crop "
                            f"({x1},{y1},{x2},{y2}). Using lower-third fallback."
                        )
                else:
                    boxes.append(
                        {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "confidence": conf,
                            "class_name": class_name,
                        }
                    )
                    logger.debug(
                        f"Detection: class={class_name} conf={conf:.2f} "
                        f"box=({x1},{y1},{x2},{y2})"
                    )

        # ── Full-image OpenCV fallback ─────────────────────────────────────
        # When YOLO finds nothing (e.g., only the plate is visible with no
        # surrounding vehicle), try to localise the plate directly on the
        # entire image using the same morphology-based approach.
        if not boxes:
            logger.warning(
                "YOLO found no detections. Running full-image OpenCV plate "
                "localisation as fallback."
            )
            ih, iw = colour_bgr.shape[:2]
            total_area = ih * iw
            # First attempt: lenient CV localisation (relaxed filters for plate-centric images)
            plate_coords = _find_plate_in_crop(colour_bgr, 0, 0, iw, ih, lenient=True)

            # Reject the CV candidate if it's too small relative to the full image
            # (< 5% area means we likely grabbed a single character blob, not the plate).
            if plate_coords is not None:
                px1, py1, px2, py2 = plate_coords
                cand_area = (px2 - px1) * (py2 - py1)
                if cand_area < total_area * 0.05:
                    logger.warning(
                        f"CV full-image candidate ({px1},{py1},{px2},{py2}) is too small "
                        f"({cand_area} px² < 5% of {total_area} px²). Discarding."
                    )
                    plate_coords = None

            if plate_coords is not None:
                px1, py1, px2, py2 = plate_coords
                boxes.append(
                    {
                        "x1": px1,
                        "y1": py1,
                        "x2": px2,
                        "y2": py2,
                        "confidence": 0.5,
                        "class_name": "license_plate(cv_full)",
                    }
                )
                logger.info(
                    f"Full-image CV fallback found plate at ({px1},{py1},{px2},{py2})"
                )
            else:
                # Last resort: treat the entire image as the plate region.
                # Handles images that ARE a plate close-up with no background
                # structure for the morphology to detect.
                logger.warning(
                    "Full-image OpenCV localisation found nothing (or too-small candidate). "
                    "Treating entire image as plate crop (last resort)."
                )
                boxes.append(
                    {
                        "x1": 0,
                        "y1": 0,
                        "x2": iw,
                        "y2": ih,
                        "confidence": 0.3,
                        "class_name": "full_image_fallback",
                    }
                )

        # Sort highest confidence first
        boxes.sort(key=lambda b: b["confidence"], reverse=True)
        logger.info(f"Detected {len(boxes)} candidate region(s)")
        return boxes


# ── Module-level singleton ─────────────────────────────────────────────────────
_detector_instance: Optional[PlateDetector] = None


def get_detector() -> PlateDetector:
    """
    Return the process-wide PlateDetector singleton.
    Thread-safe for read-only inference (YOLO inference is GIL-friendly).
    """
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = PlateDetector(
            model_path=settings.YOLO_MODEL_PATH,
            conf=settings.YOLO_CONF_THRESHOLD,
        )
    return _detector_instance
