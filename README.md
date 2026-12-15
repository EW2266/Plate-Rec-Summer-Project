# Plate-Rec-Summer-Project

An automated parking-gate system. A YOLOv8 model finds the license plate in a camera image, a plate-specific OCR model
reads it, and the `parking_gate` package logs each car's entry and exit, so no tickets or manual registration are needed. Visits are kept
in memory by default, and go to a database (SQLite, PostgreSQL, MySQL or anything else SQLAlchemy supports) as soon as
you set `DATABASE_URL`.

## Quick start

```bash
# Make your own virtual environment (git ignores venv/ and .venv/)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# PyTorch first. Everything here runs on the CPU, so the CPU build is enough and a much smaller download:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Read plates from photos and log them. With no database set, visits last for this run only.
python -m parking_gate scan images/test8.jpg

# Keep visits between runs: point it at a database.
export DATABASE_URL=sqlite:///parking.db
python -m parking_gate scan images/test1.jpg     # ENTRY  ...
python -m parking_gate parked                    # cars currently inside
python -m parking_gate read 7ABC123              # log a plate by hand, without the models

python -m unittest discover tests                # tests (only need SQLAlchemy, not the models)
```

## Reading the characters

The plate crop goes to an OCR engine. Both options run on the CPU, so no GPU (or GPU memory) is needed:

| `--ocr` | Engine | Plates in `images/` read exactly | Time per plate (CPU) |
|---|---|---|---|
| `fast-plate` (default) | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) `cct-s-v2-global-model`, trained only on license plates | 13 of 13 | ~30 ms |
| `easyocr` | [EasyOCR](https://github.com/JaidedAI/EasyOCR), a general text reader (crop enlarged and contrast-boosted first) | 2 of 13 | ~1 s |

EasyOCR confuses look-alike characters (8/B, 0/Q, 4/L) and picks up the frame text ("California", dealer names). An
earlier attempt, training Tesseract on images generated in the California plate font (`plate_img_gen.py`), did not work
either. The plate-specific model needs neither font training nor a GPU. Its weights (a few MB) download on first use.

## How the gate decides

Each plate read becomes an **entry**, an **exit** or is **ignored**:

| `--direction` | Use it for | A read means |
|---|---|---|
| `auto` (default) | one camera for both ways | an exit if the car is inside, otherwise an entry |
| `in` | an entrance camera | an entry (ignored if the car is already inside) |
| `out` | an exit camera | an exit (ignored if there is no entry on record) |

Reads are also ignored when the plate text is empty or the confidence is too low, and when the same plate was logged
less than `--cooldown` seconds ago (default 60), so a car waiting at the barrier is not logged in and straight back out.
Plates are normalised to letters and digits, so `7abc-123` and `7ABC 123` are the same car. `--camera north-in` stores
a label with each event.

## Connecting a database

Set `DATABASE_URL` (or pass `--db`) to any [SQLAlchemy URL](https://docs.sqlalchemy.org/en/20/core/engines.html#database-urls),
and install that database's driver:

| Database | URL | Driver |
|---|---|---|
| SQLite (a local file, no server) | `sqlite:///parking.db` | built in |
| PostgreSQL | `postgresql+psycopg://user:password@host:5432/parking` | `pip install "psycopg[binary]"` |
| MySQL / MariaDB | `mysql+pymysql://user:password@host:3306/parking` | `pip install pymysql` |

The `visits` table is created on first connection. To create it yourself instead, use [`schema.sql`](schema.sql):
one row per visit, with `exited_at` empty while the car is inside. See [`.env.example`](.env.example) for the settings.

From Python, the gate takes any store with the same five methods, so another backend (an HTTP API, a message queue) only
needs a class like `MemoryStore` in [`parking_gate/store.py`](parking_gate/store.py):

```python
from parking_gate import ParkingGate, open_store
from parking_gate.recognizer import PlateRecognizer

gate = ParkingGate(open_store(), PlateRecognizer(), direction="in", camera="north-in")
event = gate.handle_image("frame.jpg")
if event.opens_gate:
    ...  # raise the barrier
```

## What's here

| File | What it does |
|---|---|
| `parking_gate/` | The gate: plate detection and OCR (`recognizer.py`), entry/exit rules (`gate.py`), storage (`store.py`) and the command line |
| `schema.sql`, `.env.example` | Database table and settings |
| `requirements.txt`, `requirements-experiments.txt` | Packages for the gate, and extra ones for the experiment scripts (use a separate venv for those) |
| `tests/` | Tests for the gate rules, run against both the in-memory and SQL stores |
| `yolo_10_train.py` | Trains the YOLOv8n plate detector (the training dataset is not included) |
| `runs/` | YOLO training outputs, including the weights the gate uses (`runs/detect/train10/weights/best.pt`) |
| `plate_rec_yolo.py`, `extract_plate.py` | The original detection and OCR scripts the gate's recognizer is based on |
| `plate_caarcascade.py`, `plate_rec.py` | Earlier approaches: an OpenCV Haar cascade, and contour detection |
| `rec_pretrained.py` | Roboflow's hosted plate detector, for comparison (needs `ROBOFLOW_API_KEY`) |
| `plate_img_gen.py` | Generates synthetic character images in the plate font, from the abandoned Tesseract-training approach (`train_ocr.py` is a placeholder) |

## Credits

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0) for detection, with experiments using
  [YOLOv10](https://github.com/THU-MIG/yolov10) from Tsinghua University (THU-MIG).
- [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) by ankandrew (MIT License) reads the plates.
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) by JaidedAI and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
  for character recognition, and [Roboflow](https://roboflow.com) for the hosted detector comparison.
- [SQLAlchemy](https://www.sqlalchemy.org) for database access.
- `model/haarcascade_russian_plate_number.xml` is the pretrained Haar cascade from
  [OpenCV](https://github.com/opencv/opencv/tree/master/data/haarcascades).
- The *Penitentiary Gothic* font is by E-phemera Fonts. It is used only to generate OCR training images.
