# RoadSafe AI: pothole detection model

A small pothole **segmentation** model (U-Net, about 0.5M parameters) trained **from scratch** in PyTorch and exported to **ONNX**, so it can run in the browser (onnxruntime-web) or on a server.

> Status: add your results here after training (validation IoU, sample outputs). See `docs/MODEL_CARD.md`.

## Repo layout
```
roadsafe/        model, data prep, dataset, training, export, prediction
web/roadnet.js   browser inference for the RoadSafe AI website
kaggle/          single-file script for training on a Kaggle notebook
models/          put roadsafe.onnx here
docs/            model card
```

## Quick start
```bash
pip install -r requirements.txt

# 1. Build training data (masks OR YOLO box/polygon labels) -> data/images + data/masks (256x256)
python -m roadsafe.prep --src /path/to/raw_dataset --out data

# 2. Train (GPU recommended) -> runs/best.pt and models/roadsafe.onnx
python -m roadsafe.train --data data --epochs 60

# 3. Try it on a photo
python -m roadsafe.predict road.jpg
```

On Kaggle, use `kaggle/train_kaggle.py` (paste into one cell, add a pothole dataset, turn on GPU).

## Data
Any dataset with either mask images or YOLO `.txt` labels works. Photos with an empty label file are kept as "no pothole" examples, which helps reduce false alarms. Check the licence of every dataset you use and list it in the model card.

## Use in the website
Copy `models/roadsafe.onnx` to the site's `model/` folder and include `web/roadnet.js`. It runs the model in the browser and falls back to the existing cloud AI if the file is missing.

The preprocessing must stay identical in training and inference: stretch to 256x256, RGB, divide by 255.

## Limitations
This is an early model from a small dataset. Read `docs/MODEL_CARD.md` before relying on it.

## License
MIT, see `LICENSE`.
