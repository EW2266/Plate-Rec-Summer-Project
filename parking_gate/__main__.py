"""Command line:

  python -m parking_gate scan images/test8.jpg [--direction in|out|auto] [--ocr fast-plate|easyocr]
  python -m parking_gate read ABC123           # record a plate without the camera models
  python -m parking_gate parked                # cars currently inside

Set DATABASE_URL (or pass --db) to keep visits between runs, e.g. --db sqlite:///parking.db.
Without it, visits live in memory for this one run.
"""
import argparse
import sys
from datetime import timedelta

from .gate import DIRECTIONS, ParkingGate
from .recognizer import DEFAULT_OCR, DEFAULT_WEIGHTS, OCR_ENGINES
from .store import MemoryStore, open_store


def _print_event(event):
    line = f"{event.action.upper():8} {event.plate or '-':12}"
    if event.reason:
        line += f" ({event.reason})"
    elif event.visit:
        v = event.visit
        line += f" visit #{v.id}, in {v.entered_at:%Y-%m-%d %H:%M:%S}"
        if v.exited_at:
            line += f", out {v.exited_at:%H:%M:%S} ({v.exited_at - v.entered_at})"
    print(line)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m parking_gate", description="License-plate parking gate")
    p.add_argument("--db", help="SQLAlchemy database URL (default: $DATABASE_URL, else in memory)")
    p.add_argument("--direction", choices=DIRECTIONS, default="auto")
    p.add_argument("--camera", help="label stored with each event, e.g. north-entrance")
    p.add_argument("--cooldown", type=float, default=60, help="seconds to ignore repeat reads (default 60)")
    sub = p.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="read plates from images and record them")
    scan.add_argument("images", nargs="+")
    scan.add_argument("--weights", default=DEFAULT_WEIGHTS)
    scan.add_argument("--ocr", choices=OCR_ENGINES, default=DEFAULT_OCR, help="OCR engine (default %(default)s)")
    read = sub.add_parser("read", help="record plates typed in, without the models")
    read.add_argument("plates", nargs="+")
    sub.add_parser("parked", help="list cars currently inside")
    args = p.parse_args(argv)

    store = open_store(args.db)
    if isinstance(store, MemoryStore):
        print("(no DATABASE_URL: visits are kept in memory for this run only)", file=sys.stderr)
    try:
        if args.command == "parked":
            for v in store.parked():
                print(f"{v.plate:12} in since {v.entered_at:%Y-%m-%d %H:%M:%S}  visit #{v.id}")
            return 0

        recognizer = None
        if args.command == "scan":
            from .recognizer import PlateRecognizer
            recognizer = PlateRecognizer(args.weights, args.ocr)
        gate = ParkingGate(store, recognizer, args.direction, timedelta(seconds=args.cooldown), camera=args.camera)
        if args.command == "scan":
            for image in args.images:
                _print_event(gate.handle_image(image))
        else:
            for plate in args.plates:
                _print_event(gate.handle_read(plate))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
