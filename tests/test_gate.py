"""Run with: python -m unittest discover tests"""
import unittest
from datetime import datetime, timedelta, timezone

from parking_gate import MemoryStore, ParkingGate, normalize_plate
from parking_gate.plates import plate_from_ocr

T0 = datetime(2024, 6, 1, 8, 0, tzinfo=timezone.utc)


def minutes(n):
    return T0 + timedelta(minutes=n)


class PlateTextTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_plate(" 7abc-123 "), "7ABC123")
        self.assertEqual(normalize_plate(None), "")

    def test_ocr_drops_low_confidence_tokens(self):
        results = [(None, "California", 0.2), (None, "7ABC", 0.9), (None, "123", 0.8)]
        self.assertEqual(plate_from_ocr(results), ("7ABC123", 0.8))
        self.assertEqual(plate_from_ocr([(None, "--", 0.9)]), ("", 0.0))


class GateBehaviour:
    """Shared tests, run against each store."""

    def make_store(self):
        raise NotImplementedError

    def setUp(self):
        self.store = self.make_store()
        self.gate = ParkingGate(self.store, cooldown=timedelta(seconds=60))

    def tearDown(self):
        self.store.close()

    def test_auto_enters_then_exits(self):
        entry = self.gate.handle_read("7abc 123", 0.9, minutes(0))
        self.assertEqual(entry.action, "entry")
        self.assertEqual([v.plate for v in self.store.parked()], ["7ABC123"])

        exit_ = self.gate.handle_read("7ABC123", 0.8, minutes(90))
        self.assertEqual(exit_.action, "exit")
        self.assertEqual(exit_.visit.id, entry.visit.id)
        self.assertEqual(exit_.visit.exited_at - exit_.visit.entered_at, timedelta(minutes=90))
        self.assertEqual(self.store.parked(), [])

        again = self.gate.handle_read("7ABC123", 0.9, minutes(200))
        self.assertEqual(again.action, "entry")
        self.assertNotEqual(again.visit.id, entry.visit.id)

    def test_cooldown_ignores_repeat_reads(self):
        self.gate.handle_read("7ABC123", 0.9, minutes(0))
        repeat = self.gate.handle_read("7ABC123", 0.9, minutes(0.5))
        self.assertEqual((repeat.action, repeat.reason), ("ignored", "seen moments ago"))
        self.assertEqual(len(self.store.parked()), 1)

    def test_low_confidence_and_empty_reads_are_ignored(self):
        self.assertEqual(self.gate.handle_read("7ABC123", 0.1, minutes(0)).action, "ignored")
        self.assertEqual(self.gate.handle_read("", 0.9, minutes(0)).action, "ignored")
        self.assertEqual(self.store.parked(), [])

    def test_fixed_direction_cameras(self):
        entrance = ParkingGate(self.store, direction="in", camera="north-in")
        exit_cam = ParkingGate(self.store, direction="out", camera="north-out")
        self.assertEqual(exit_cam.handle_read("8XYZ999", 0.9, minutes(0)).reason, "no entry on record")
        self.assertEqual(entrance.handle_read("8XYZ999", 0.9, minutes(1)).action, "entry")
        self.assertIn("already inside", entrance.handle_read("8XYZ999", 0.9, minutes(30)).reason)
        out = exit_cam.handle_read("8XYZ999", 0.9, minutes(60))
        self.assertEqual(out.action, "exit")
        self.assertEqual((out.visit.entry_camera, out.visit.exit_camera), ("north-in", "north-out"))

    def test_bad_direction(self):
        with self.assertRaises(ValueError):
            ParkingGate(self.store, direction="sideways")


class MemoryStoreGateTests(GateBehaviour, unittest.TestCase):
    def make_store(self):
        return MemoryStore()


try:
    import sqlalchemy  # noqa: F401
    HAVE_SQLALCHEMY = True
except ImportError:
    HAVE_SQLALCHEMY = False


@unittest.skipUnless(HAVE_SQLALCHEMY, "SQLAlchemy is not installed")
class SqlStoreGateTests(GateBehaviour, unittest.TestCase):
    def make_store(self):
        from parking_gate import SqlStore
        return SqlStore("sqlite://")  # in-memory SQLite stands in for any SQL database


class FakeRecognizer:
    def __init__(self, reads):
        self.reads = reads

    def read(self, image):
        return self.reads


class ImageTests(unittest.TestCase):
    def test_uses_most_confident_read(self):
        from parking_gate.recognizer import PlateRead
        reads = [PlateRead("7ABC123", 0.9, (0, 0, 1, 1)), PlateRead("7A8C123", 0.4, (0, 0, 1, 1))]
        gate = ParkingGate(MemoryStore(), FakeRecognizer(reads))
        self.assertEqual(gate.handle_image("car.jpg", minutes(0)).plate, "7ABC123")
        self.assertEqual(ParkingGate(MemoryStore(), FakeRecognizer([])).handle_image("x").reason, "no plate found")



class FastPlateOcrTests(unittest.TestCase):
    """The adapter around fast-plate-ocr, with a stand-in for the model."""

    def make(self, plate, probs):
        import types
        from parking_gate.recognizer import FastPlateOcr
        prediction = types.SimpleNamespace(plate=plate, char_probs=probs)
        ocr = FastPlateOcr.__new__(FastPlateOcr)  # skip loading the real model
        ocr._model = types.SimpleNamespace(run=lambda crop, return_confidence: [prediction])
        return ocr

    def test_confidence_is_least_sure_character(self):
        import numpy as np
        self.assertEqual(self.make("9kic-332", np.array([0.99, 0.6, 0.95])).read(None), ("9KIC332", 0.6))

    def test_empty_plate(self):
        self.assertEqual(self.make("___", None).read(None), ("", 0.0))

    def test_unknown_engine(self):
        from parking_gate.recognizer import PlateRecognizer
        with self.assertRaises(ValueError):
            PlateRecognizer(ocr="tesseract")

if __name__ == "__main__":
    unittest.main()
