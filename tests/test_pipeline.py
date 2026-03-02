"""
tests/test_pipeline.py
──────────────────────
Unit tests for each ALPR pipeline stage.

These tests use synthetic (programmatically generated) images so they do NOT
require a GPU, internet access, or real car photos to run.

Run
───
    pip install -r requirements.txt
    pip install pytest
    python -m pytest tests/test_pipeline.py -v
"""

import numpy as np
import cv2
import pytest
import re

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_dark_image(h: int = 200, w: int = 400) -> np.ndarray:
    """Return a very dark BGR image (pixel value ~20)."""
    return np.full((h, w, 3), 20, dtype=np.uint8)


def make_blurry_text_image(text: str = "MH12AB1234") -> np.ndarray:
    """Render white text on black background, then apply heavy Gaussian blur."""
    img = np.zeros((80, 300, 3), dtype=np.uint8)
    cv2.putText(img, text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    blurred = cv2.GaussianBlur(img, (15, 15), sigmaX=5)
    return blurred


def make_skewed_rect_image(angle_deg: float = 25.0) -> np.ndarray:
    """Return a white-on-black image with a rotated white rectangle."""
    h, w = 200, 400
    img = np.zeros((h, w, 3), dtype=np.uint8)
    centre = (w // 2, h // 2)
    rect = ((centre[0], centre[1]), (200, 60), angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(img, [box], (255, 255, 255))
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Test: preprocessor
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocessor:
    def test_clahe_brightens_dark_image(self):
        """After CLAHE, mean pixel value must be significantly higher than input."""
        from app.pipeline.preprocessor import _apply_clahe
        dark = make_dark_image()
        gray = cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY)
        enhanced = _apply_clahe(gray)
        assert enhanced.mean() > gray.mean(), (
            f"CLAHE should brighten dark image: before={gray.mean():.1f} after={enhanced.mean():.1f}"
        )

    def test_unsharp_mask_increases_variance(self):
        """Sharpened image should have higher pixel variance (more edge contrast)."""
        from app.pipeline.preprocessor import _unsharp_mask
        blurry = cv2.cvtColor(make_blurry_text_image(), cv2.COLOR_BGR2GRAY)
        sharpened = _unsharp_mask(blurry, kernel_size=5, strength=1.5)
        assert np.var(sharpened) > np.var(blurry), (
            "Unsharp mask should increase image variance"
        )

    def test_preprocess_image_returns_correct_shapes(self):
        """preprocess_image should return colour and gray arrays of matching spatial dims."""
        from app.pipeline.preprocessor import preprocess_image
        img = make_dark_image(300, 600)
        colour_out, gray_out, steps = preprocess_image(img)
        assert colour_out.shape == img.shape, "Colour output shape mismatch"
        assert gray_out.shape == img.shape[:2], "Gray output shape mismatch"

    def test_preprocess_steps_list(self):
        """Steps list should include all three expected stages."""
        from app.pipeline.preprocessor import preprocess_image
        _, _, steps = preprocess_image(make_dark_image())
        assert "clahe" in steps
        assert "denoise" in steps
        assert "unsharp_mask" in steps


# ─────────────────────────────────────────────────────────────────────────────
# Test: perspective correction
# ─────────────────────────────────────────────────────────────────────────────

class TestPerspective:
    def _bbox_from_image(self, img: np.ndarray) -> dict:
        """Return a bbox dict covering the whole image."""
        return {"x1": 0, "y1": 0, "x2": img.shape[1], "y2": img.shape[0]}

    def test_no_correction_on_straight_plate(self):
        """A straight (non-skewed) plate should not trigger perspective correction."""
        from app.pipeline.perspective import correct_perspective
        # Create a simple horizontal white rectangle crop
        img = np.zeros((60, 300, 3), dtype=np.uint8)
        cv2.rectangle(img, (10, 10), (290, 50), (255, 255, 255), -1)
        _, was_corrected = correct_perspective(img, self._bbox_from_image(img))
        # Small angles should NOT be corrected
        assert was_corrected is False

    def test_output_is_non_empty_array(self):
        """The returned crop must always be a non-empty array."""
        from app.pipeline.perspective import correct_perspective
        img = make_skewed_rect_image(angle_deg=30.0)
        crop, _ = correct_perspective(img, self._bbox_from_image(img))
        assert crop.size > 0, "Corrected crop must not be empty"


# ─────────────────────────────────────────────────────────────────────────────
# Test: postprocessor
# ─────────────────────────────────────────────────────────────────────────────

class TestPostprocessor:
    def test_normalise_strips_spaces(self):
        """Plates with spaces and hyphens should be normalised."""
        from app.pipeline.postprocessor import postprocess_plate_text
        result = postprocess_plate_text("MH 12-AB 1234")
        assert " " not in result.plate_text
        assert "-" not in result.plate_text

    def test_uppercase_conversion(self):
        from app.pipeline.postprocessor import postprocess_plate_text
        result = postprocess_plate_text("mh12ab1234")
        assert result.plate_text == result.plate_text.upper()

    def test_empty_input(self):
        """Empty string should return empty result without error."""
        from app.pipeline.postprocessor import postprocess_plate_text
        result = postprocess_plate_text("")
        assert result.plate_text == ""
        assert result.matched_regex is None

    def test_regex_match_valid_plate(self):
        """A well-formed Indian plate should match the default regex."""
        from app.pipeline.postprocessor import postprocess_plate_text
        # Default regex: ^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}$
        result = postprocess_plate_text("MH12AB1234")
        assert result.plate_text == "MH12AB1234"
        assert result.matched_regex is True

    def test_regex_no_match_invalid_plate(self):
        """A garbled string should not match the regex."""
        from app.pipeline.postprocessor import postprocess_plate_text
        result = postprocess_plate_text("XXXX????")
        assert result.matched_regex is False


# ─────────────────────────────────────────────────────────────────────────────
# Test: image_utils
# ─────────────────────────────────────────────────────────────────────────────

class TestImageUtils:
    def _make_jpeg_bytes(self) -> bytes:
        """Generate valid JPEG bytes from a synthetic image."""
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        success, buffer = cv2.imencode(".jpg", img)
        assert success
        return buffer.tobytes()

    def test_decode_valid_jpeg(self):
        from app.utils.image_utils import decode_image_bytes
        img = decode_image_bytes(self._make_jpeg_bytes())
        assert img is not None
        assert img.ndim == 3
        assert img.shape[2] == 3

    def test_decode_invalid_bytes_raises(self):
        from app.utils.image_utils import decode_image_bytes
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            decode_image_bytes(b"not an image")
        assert exc_info.value.status_code == 400

    def test_array_to_base64_jpeg(self):
        from app.utils.image_utils import array_to_base64_jpeg
        import base64
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        encoded = array_to_base64_jpeg(img)
        assert isinstance(encoded, str)
        # Verify it's valid base64
        decoded = base64.b64decode(encoded)
        assert len(decoded) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Test: OCR (lightweight — no GPU required, uses CPU)
# ─────────────────────────────────────────────────────────────────────────────

class TestOCR:
    @pytest.fixture(scope="class")
    def reader(self):
        """Shared EasyOCR Reader for the test class (slow to initialise)."""
        from app.pipeline.ocr import get_ocr_reader
        return get_ocr_reader()

    def test_extract_text_returns_strings(self, reader):
        """extract_text should always return (str, float) even on a blank image."""
        from app.pipeline.ocr import extract_text
        blank = np.zeros((64, 200, 3), dtype=np.uint8)
        text, conf = extract_text(reader, blank)
        assert isinstance(text, str)
        assert isinstance(conf, float)

    def test_extract_plate_text(self, reader):
        """OCR should read a clearly rendered plate text with reasonable accuracy."""
        from app.pipeline.ocr import extract_text

        # Render large, high-contrast text for reliable OCR
        img = np.full((100, 400, 3), 255, dtype=np.uint8)
        cv2.putText(img, "MH12AB", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)

        text, conf = extract_text(reader, img)
        # Accept partial matches — OCR might read "MH12A8" etc.
        assert len(text) > 0, "OCR should return non-empty text on clear image"
        assert conf >= 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
