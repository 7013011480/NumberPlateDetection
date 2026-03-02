"""
postprocessor.py
────────────────
Cleans the raw OCR output to produce a canonical licence plate string.

Two-stage cleanup
─────────────────
1. Character substitution: fix common visually-similar OCR confusions.
     O ↔ 0   (letter O vs digit zero)
     I ↔ 1   (letter I vs digit one)
     S ↔ 5   (letter S vs digit five)
     B ↔ 8   (letter B vs digit eight)
   These are applied positionally based on whether a character is expected to
   be alpha or numeric per the configured plate format.

2. Regex validation: test the cleaned string against `settings.PLATE_REGEX_PATTERN`.
   If it matches, return it. If it does not match, return the cleaned string anyway
   (the API caller can decide what to do with an unmatched plate).

Usage
-----
    from app.pipeline.postprocessor import postprocess_plate_text
    result = postprocess_plate_text("MH12 AB1234")
    # → PostProcessResult(plate_text="MH12AB1234", matched_regex=True)
"""

import re
from dataclasses import dataclass
from loguru import logger

from app.config import settings


# ── Confusion maps ─────────────────────────────────────────────────────────────
# Characters that look like digits but are often read as letters
_LETTER_TO_DIGIT: dict[str, str] = {
    "O": "0",
    "I": "1",
    "S": "5",
    "B": "8",
    "G": "6",
    "Z": "2",
}

# Characters that look like letters but are often read as digits
_DIGIT_TO_LETTER: dict[str, str] = {v: k for k, v in _LETTER_TO_DIGIT.items()}


@dataclass
class PostProcessResult:
    plate_text: str
    matched_regex: bool | None


def _normalise(raw: str) -> str:
    """
    Basic normalisation: strip surrounding whitespace, remove internal spaces,
    convert to uppercase.

    Args:
        raw: OCR output string.

    Returns:
        Normalised uppercase string with no whitespace.
    """
    # Remove whitespace, dashes, and any non-alphanumeric noise (*, }, |, etc.)
    cleaned = raw.strip().upper().replace(" ", "").replace("-", "")
    cleaned = "".join(ch for ch in cleaned if ch.isalnum())
    return cleaned


def _positional_correction(text: str) -> str:
    """
    Apply character corrections based on the expected format of common number
    plate schemas.

    Strategy (zone-based):
      The plate is split into contiguous runs of similar characters.
      For each run:
        • If the run is predominantly alphabetic (>= 60% letters), treat it as
          an alpha zone and convert digit-lookalike chars to their letter equiv.
        • If the run is predominantly numeric (>= 60% digits), treat it as a
          digit zone and convert letter-lookalike chars to their digit equiv.
        • Mixed runs are left unchanged to avoid over-correction.

    This avoids the old neighbour-count approach that wrongly converted
    'B' → '8' or '6' → 'G' in plates like WB96J3408.

    Args:
        text: Normalised uppercase plate string.

    Returns:
        String with likely misread characters corrected.
    """
    if not text:
        return text

    # Split text into runs of (all-alpha / all-digit / mixed) segments
    # by grouping consecutive characters of the same type.
    import itertools

    def char_type(c: str) -> str:
        if c.isalpha():
            return "alpha"
        if c.isdigit():
            return "digit"
        return "other"

    result: list[str] = []
    for _, group in itertools.groupby(text, key=char_type):
        segment = list(group)
        alpha_cnt = sum(1 for c in segment if c.isalpha())
        digit_cnt = sum(1 for c in segment if c.isdigit())
        total = len(segment)

        if total == 0:
            continue

        alpha_ratio = alpha_cnt / total
        digit_ratio = digit_cnt / total

        if alpha_ratio >= 0.6:
            # Alpha zone: digits that look like letters → convert to letters
            for c in segment:
                result.append(_DIGIT_TO_LETTER.get(c, c) if c.isdigit() else c)
        elif digit_ratio >= 0.6:
            # Digit zone: letters that look like digits → convert to digits
            for c in segment:
                result.append(_LETTER_TO_DIGIT.get(c, c) if c.isalpha() else c)
        else:
            # Mixed or other — leave as-is
            result.extend(segment)

    return "".join(result)


def postprocess_plate_text(raw_ocr_text: str) -> PostProcessResult:
    """
    Full post-processing pipeline for raw OCR plate text.

    Args:
        raw_ocr_text: String as returned by the OCR module.

    Returns:
        PostProcessResult with the cleaned plate text and a regex match flag.
    """
    if not raw_ocr_text:
        return PostProcessResult(plate_text="", matched_regex=None)

    # Stage 1: Normalise
    normalised = _normalise(raw_ocr_text)
    logger.debug(f"Post-process normalised: '{normalised}'")

    # Stage 2: Positional character correction
    corrected = _positional_correction(normalised)
    logger.debug(f"Post-process corrected: '{corrected}'")

    # Stage 3: Regex validation + substring extraction
    matched = None
    pattern = settings.PLATE_REGEX_PATTERN
    if pattern:
        if re.match(pattern, corrected):
            matched = True
            logger.info(f"Plate '{corrected}' matched regex pattern.")
        else:
            # Try to extract a plate-format substring from the corrected text.
            # This handles cases where OCR prepends/appends extra characters
            # (e.g., 'IWB96J3408' contains valid plate 'WB96J3408' starting at pos 1).
            # Use a search pattern that strips anchors from the configured regex.
            search_pattern = pattern.lstrip("^").rstrip("$")
            found = re.search(search_pattern, corrected)
            if found:
                extracted = found.group(0)
                logger.info(
                    f"Plate '{extracted}' extracted from OCR string '{corrected}' "
                    "via regex search."
                )
                corrected = extracted
                matched = True
            else:
                logger.warning(
                    f"Plate '{corrected}' did NOT match regex '{pattern}'. "
                    "Returning corrected text as-is."
                )
                matched = False

    return PostProcessResult(plate_text=corrected, matched_regex=matched)
