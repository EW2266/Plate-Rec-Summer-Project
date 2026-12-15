# Plate-Rec-Summer-Project

An automated parking-gate prototype. It detects license plates in car photos, reads the characters with OCR, and is
meant to log entry and exit in a database so no tickets or manual registration are needed.

## What's here

| File | What it does |
|---|---|
| `yolo_10_train.py` | Trains a YOLOv8n plate detector (the training dataset is not included) |
| `plate_rec_yolo.py` | Detects a plate with the trained model, crops it and reads it with EasyOCR |
| `plate_caarcascade.py` | An earlier approach that uses an OpenCV Haar cascade instead of YOLO |
| `plate_img_gen.py` | Generates synthetic character images in a plate-style font, for Tesseract training (`train_ocr.py` is a placeholder) |
| `extract_plate.py`, `plate_rec.py`, `rec_pretrained.py` | Experiments with other detection and OCR pipelines |
| `runs/` | YOLO training outputs, including weights |

## Credits

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0) for detection, with experiments using
  [YOLOv10](https://github.com/THU-MIG/yolov10) from Tsinghua University (THU-MIG).
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) by JaidedAI and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
  for character recognition.
- `model/haarcascade_russian_plate_number.xml` comes from [OpenCV](https://github.com/opencv/opencv/tree/master/data/haarcascades)
  and is covered by the Intel license agreement in that file's header.
- The *Penitentiary Gothic* font is by [E-phemera Fonts](https://www.fontzillion.com/fonts/e-phemera). It is used only to
  generate OCR training images.
