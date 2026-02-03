# Face Emotion Detection with CNN

This project provides a lightweight Convolutional Neural Network (CNN) pipeline for face emotion detection. It is designed to work with image folders laid out by class name and supports training and inference from the command line.

## Project Structure

```
.
├── src/
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   └── predict.py
├── data/
├── models/
└── requirements.txt
```

## Dataset Layout

Prepare your dataset in the following format:

```
DATASET_ROOT/
├── train/
│   ├── angry/
│   ├── happy/
│   ├── sad/
│   └── ...
└── val/
    ├── angry/
    ├── happy/
    ├── sad/
    └── ...
```

Images can be grayscale or RGB. They are resized to 48x48 by default.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python -m src.train \
  --data-dir /path/to/DATASET_ROOT \
  --epochs 30 \
  --batch-size 64 \
  --model-out models/fer_cnn.keras
```

## Prediction

```bash
python -m src.predict \
  --model-path models/fer_cnn.keras \
  --image-path /path/to/image.jpg
```

## Notes

- The model is intentionally compact and can be extended with additional layers or regularization.
- Update `src/model.py` if you want a deeper network or different input sizes.
