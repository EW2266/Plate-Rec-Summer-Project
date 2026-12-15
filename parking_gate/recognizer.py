"""Finding plates in a photo (YOLO) and reading their characters (an OCR engine).

Two OCR engines, both run on the CPU, so no GPU memory is needed:
  "fast-plate"  fast-plate-ocr, a small model trained only on license plates (default; ~30 ms a plate)
  "easyocr"     EasyOCR, a general text reader; kept for comparison, it misreads plates far more often
"""
from dataclasses import dataclass

from .plates import normalize_plate, plate_from_ocr

DEFAULT_WEIGHTS = "runs/detect/train10/weights/best.pt"
DEFAULT_OCR = "fast-plate"
OCR_ENGINES = ("fast-plate", "easyocr")
FAST_PLATE_MODEL = "cct-s-v2-global-model"
_PLATE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


@dataclass
class PlateRead:
    plate: str
    confidence: float  # detector confidence x OCR confidence
    box: tuple  # (x1, y1, x2, y2) in image pixels


class FastPlateOcr:
    """fast-plate-ocr: reads a plate crop in one pass, with a confidence for every character."""

    def __init__(self, model=FAST_PLATE_MODEL):
        from fast_plate_ocr import LicensePlateRecognizer
        self._model = LicensePlateRecognizer(model, device="cpu")

    def read(self, crop):
        """crop: an RGB numpy array. Returns (plate, confidence), confidence being the least sure character's."""
        prediction = self._model.run(crop, return_confidence=True)[0]
        plate = normalize_plate(prediction.plate)
        if not plate:
            return "", 0.0
        probs = prediction.char_probs
        return plate, float(probs.min()) if probs is not None and len(probs) else 1.0


class EasyOcr:
    """EasyOCR, with the crop enlarged and contrast-boosted, which it needs for small plates."""

    def __init__(self, min_confidence=0.35):
        import easyocr
        self._reader = easyocr.Reader(["en"], gpu=False)
        self.min_confidence = min_confidence

    def read(self, crop):
        import cv2

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        scale = max(1.0, 200 / gray.shape[0])
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        results = self._reader.readtext(gray, allowlist=_PLATE_CHARS)
        return plate_from_ocr(results, self.min_confidence)


def make_ocr(engine=DEFAULT_OCR):
    if engine == "fast-plate":
        return FastPlateOcr()
    if engine == "easyocr":
        return EasyOcr()
    raise ValueError(f"ocr engine must be one of {OCR_ENGINES}")


class PlateRecognizer:
    """Finds plates in an image and reads them. The models load on first use."""

    def __init__(self, weights=DEFAULT_WEIGHTS, ocr=DEFAULT_OCR, min_box_confidence=0.5):
        if isinstance(ocr, str) and ocr not in OCR_ENGINES:
            raise ValueError(f"ocr engine must be one of {OCR_ENGINES}")
        self.weights = weights
        self.ocr = ocr  # an engine name, or any object with read(crop) -> (plate, confidence)
        self.min_box_confidence = min_box_confidence
        self._detector = None

    def _load(self):
        if self._detector is None:
            from ultralytics import YOLO
            self._detector = YOLO(self.weights)
            if isinstance(self.ocr, str):
                self.ocr = make_ocr(self.ocr)

    def read(self, image):
        """image: a file path or a PIL image. Returns PlateReads, most confident first."""
        import numpy as np
        from PIL import Image

        self._load()
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")

        reads = []
        for box in self._detector(image, verbose=False)[0].boxes:
            box_conf = float(box.conf[0])
            if box_conf < self.min_box_confidence:
                continue
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
            plate, ocr_conf = self.ocr.read(np.array(image.crop((x1, y1, x2, y2))))
            if plate:
                reads.append(PlateRead(plate, box_conf * ocr_conf, (x1, y1, x2, y2)))
        return sorted(reads, key=lambda r: r.confidence, reverse=True)
