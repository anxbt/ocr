# 07 · Scripts & Reproduction

All training/eval runs on Modal (GPU). Local env: conda `examocr` (python at `/Users/rishav/miniconda3/envs/examocr/bin/python`). Modal CLI authenticated to workspace `team-2173`.

## Scripts (in `scripts/`)
| Script | Purpose |
|---|---|
| `normalize_hand_bbox.py` | 4 reviewer batches → `data/manually_bbox_data/` (serial names, md5 dedup, manifest with is_primary) |
| `prepare_yolo_manual.py` | `manually_bbox_data` → `data/yolo_manual/` (6-class YOLO format, frozen 80/10/10 split, split.json) |
| `modal_train.py` | Modal app: training + prediction + evaluation functions (below) |

## modal_train.py functions
- `train_yolo(size,epochs,imgsz)` / `train_rfdetr(size,epochs,resolution)` — train; write weights+metrics to volume.
- `predict_yolo` / `predict_rfdetr(size,split,n,conf)` — render predictions.
- `eval_rfdetr(size,degrade)` — class-agnostic precision/recall/miss/FP on full test set; `degrade=True` = compression sim.
- `eval_rfdetr_detailed(size,conf)` — class-aware per-bucket recall/miss + missed-box manifest + RED/GREEN renders.
- `compare_render(size,n,conf)` — 3-panel GT|clean|compressed.

## Reproduce (commands)
```bash
# 0. data (local)
python scripts/normalize_hand_bbox.py
python scripts/prepare_yolo_manual.py
# 1. modal setup
pip install modal && modal token new
modal volume create exam-detector-vol
modal volume put exam-detector-vol data/yolo_manual /yolo_manual
# 2. train (parallel)
modal run scripts/modal_train.py --models rfdetr:s:768,rfdetr:m:768,yolo:m:1280,yolo:l:1024 --epochs 150
# 3. evaluate
modal run scripts/modal_train.py::eval_rfdetr --size m            # clean
modal run scripts/modal_train.py::eval_rfdetr --size m --degrade  # compressed
modal run scripts/modal_train.py::eval_rfdetr_detailed --size m --conf 0.25
modal run scripts/modal_train.py::compare_render --size m --n 6 --conf 0.25
# 4. fetch results
modal volume get exam-detector-vol /runs/eval ./runs/eval
```
Outputs land on volume `/runs/...`; metric JSONs + renders downloaded into `runs/round2_benchmark/eval/`.
