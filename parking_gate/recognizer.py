"""YOLO plate detection + EasyOCR reading, as in plate_rec_yolo.py, packaged for reuse."""
from dataclasses import dataclass

from .plates import plate_from_ocr

DEFAULT_WEIGHTS = "runs/detect/train10/weights/best.pt"


@dataclass
class PlateRead:
    plate: str
    confidence: float  # detector confidence x OCR confidence
    box: tuple  # (x1, y1, x2, y2) in image pixels


class PlateRecognizer:
    """Finds plates in an image and reads them. The models load on first use."""

    def __init__(self, weights=DEFAULT_WEIGHTS, min_box_confidence=0.5, min_ocr_confidence=0.35, gpu=False):
        self.weights = weights
        self.min_box_confidence = min_box_confidence
        self.min_ocr_confidence = min_ocr_confidence
        self.gpu = gpu
        self._detector = None
        self._reader = None

    def _load(self):
        if self._detector is None:
            from ultralytics import YOLO
            import easyocr
            self._detector = YOLO(self.weights)
            self._reader = easyocr.Reader(["en"], gpu=self.gpu)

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
            crop = np.array(image.crop((x1, y1, x2, y2)))
            plate, ocr_conf = plate_from_ocr(self._reader.readtext(crop), self.min_ocr_confidence)
            if plate:
                reads.append(PlateRead(plate, box_conf * ocr_conf, (x1, y1, x2, y2)))
        return sorted(reads, key=lambda r: r.confidence, reverse=True)
