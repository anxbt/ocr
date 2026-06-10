#!/usr/bin/env bash
# Train YOLOv11n on the prepared 3-class dataset.
# Runs from the project root. Uses Apple MPS for training speed.
#
# Outputs land in: runs/detect/tier1_baseline/
#   weights/best.pt   (the trained model - what eval uses)
#   weights/last.pt   (final epoch)
#   results.csv       (per-epoch metrics)
#   confusion_matrix.png
#   results.png       (loss + mAP curves)

set -euo pipefail
cd "$(dirname "$0")/.."

PY=/Users/rishav/miniconda3/envs/examocr/bin/python

"${PY}" -c "
from ultralytics import YOLO
model = YOLO('yolo11n.pt')
model.train(
    data='data/yolo/data.yaml',
    epochs=100,
    patience=20,
    imgsz=1280,
    batch=8,
    device='mps',
    seed=42,
    name='tier1_baseline',
    project='runs/detect',
    exist_ok=True,
    verbose=True,
)
"
