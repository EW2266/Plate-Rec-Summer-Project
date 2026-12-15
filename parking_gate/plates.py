"""Turning raw OCR output into a plate number."""
import re

_NOT_PLATE_CHARS = re.compile(r"[^A-Z0-9]")


def normalize_plate(text: str) -> str:
    """Uppercase and keep only letters and digits, so 'abc-123 ' and 'ABC 123' match."""
    return _NOT_PLATE_CHARS.sub("", (text or "").upper())


def plate_from_ocr(results, min_confidence: float = 0.35):
    """Join EasyOCR results ([(box, text, confidence), ...]) into one plate.

    Tokens below min_confidence are dropped (state names, frame text, noise).
    Returns (plate, confidence) where confidence is the lowest kept token's, or ("", 0.0).
    """
    kept = [(text, conf) for _box, text, conf in results if conf >= min_confidence]
    plate = normalize_plate("".join(text for text, _ in kept))
    if not plate:
        return "", 0.0
    return plate, min(conf for _, conf in kept)
