# 02 · Methodology

## Architecture
Single cheap detector + a static rule table. **No VLM at inference.** The detector outputs boxes + 1 of 6 classes + confidence; a dict maps class → {hide, keep, manual_review}.

## Model choice: RF-DETR (front-runner) vs YOLO26
- **RF-DETR** (Roboflow, 2025, Apache-2.0): transformer detector on a DINOv2 backbone; designed/benchmarked to win on **small custom datasets** (our case). NOT the same as RT-DETR (Baidu, 2023).
- **YOLO26** (Ultralytics, AGPL-3.0): CNN detector; fast, edge/CPU-friendly, quantizes better.
- **Why RF-DETR:** at fair resolution it leads (see `03`), still improves with resolution while YOLO plateaued, and is license-clean to ship. YOLO kept as CPU/edge fallback.
- Honest caveat: current lead is a near-tie (0.186 vs 0.185 mAP50-95) — full-resolution run is the decider.

## Infrastructure (Modal)
- App `exam-detector`; persistent Volume `exam-detector-vol`; GPU = L4 (24 GB).
- Workspace `team-2173`. Source: `scripts/modal_train.py`.
- Functions in `modal_train.py`:
  - `train_yolo(size, epochs, imgsz)` · `train_rfdetr(size, epochs, resolution)`
  - `predict_yolo`, `predict_rfdetr` (render predictions)
  - `eval_rfdetr` (class-agnostic precision/recall/miss/FP, + compression `degrade` mode)
  - `eval_rfdetr_detailed` (class-aware per-bucket recall/miss + miss renders)
  - `compare_render` (3-panel: GT | clean | compressed)
- GPU concurrency cap on the workspace = ~5 (observed; jobs beyond 5 queue). [verified, observed]

## Training config
- COCO dataset for RF-DETR is **derived from the same frozen YOLO split** (`_build_coco_on_volume`) → fair, identical splits across models.
- Resolutions used: YOLO 1024/1280px; RF-DETR 500px(default round 1) / 768px(round 2). RF-DETR resolution must be a multiple of 32 (e.g. 768, 1024). [verified — learned from a failed 784px run]
- Epochs: 100 (round 1) / 150 (round 2). YOLO best-checkpoint kept (it overfits ~epoch 48).
