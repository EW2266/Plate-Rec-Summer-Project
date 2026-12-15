"""Deciding whether a plate read is an entry, an exit, or something to ignore."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from .plates import normalize_plate
from .store import PlateStore, Visit, utcnow

DIRECTIONS = ("in", "out", "auto")


@dataclass
class GateEvent:
    action: str  # "entry", "exit" or "ignored"
    plate: str
    reason: str = ""
    visit: Optional[Visit] = None

    @property
    def opens_gate(self) -> bool:
        return self.action in ("entry", "exit")


class ParkingGate:
    """
    direction:
      "in"   an entrance camera: every read is an entry
      "out"  an exit camera: every read is an exit
      "auto" one camera for both: a car already inside is leaving, otherwise it is arriving
    cooldown: reads of the same plate this soon after its last entry or exit are ignored,
      so a car waiting in front of the camera is not logged in and straight back out.
    """

    def __init__(self, store: PlateStore, recognizer=None, direction="auto",
                 cooldown=timedelta(seconds=60), min_confidence=0.3, camera=None):
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        self.store = store
        self.recognizer = recognizer
        self.direction = direction
        self.cooldown = cooldown
        self.min_confidence = min_confidence
        self.camera = camera

    def handle_read(self, plate: str, confidence: float = 1.0, at: Optional[datetime] = None) -> GateEvent:
        plate = normalize_plate(plate)
        at = at or utcnow()
        if not plate:
            return GateEvent("ignored", plate, "no plate text")
        if confidence < self.min_confidence:
            return GateEvent("ignored", plate, f"low confidence ({confidence:.2f})")

        last = self.store.latest_visit(plate)
        if last is not None:
            last_seen = last.entered_at if last.is_open else last.exited_at
            if at - last_seen < self.cooldown:
                return GateEvent("ignored", plate, "seen moments ago", last)

        inside = last is not None and last.is_open
        if self.direction == "in" or (self.direction == "auto" and not inside):
            if inside:
                return GateEvent("ignored", plate, "already inside: its exit was not recorded", last)
            return GateEvent("entry", plate, visit=self.store.open_visit(plate, at, confidence, self.camera))

        if not inside:
            return GateEvent("ignored", plate, "no entry on record", last)
        return GateEvent("exit", plate, visit=self.store.close_visit(last.id, at, confidence, self.camera))

    def handle_image(self, image, at: Optional[datetime] = None) -> GateEvent:
        """Read the most confident plate in the image and handle it."""
        if self.recognizer is None:
            raise RuntimeError("ParkingGate needs a recognizer to handle images")
        reads = self.recognizer.read(image)
        if not reads:
            return GateEvent("ignored", "", "no plate found")
        best = reads[0]
        return self.handle_read(best.plate, best.confidence, at)
