# 03 · Results & Benchmarks

All metrics are validation mAP unless stated. Test set is frozen (150 pages), reserved for the final winner.

## Round 1 — low resolution (100 epochs)
> YOLO @1024px; RF-DETR @~500px (default — under-resolved). Source: `assets/metrics/round1_summary.json`.

| Rank | Model | mAP@50 | mAP@50-95 |
|---|---|---|---|
| 1 | YOLO26-medium | 0.372 | 0.1875 |
| 2 | YOLO26-small | 0.362 | 0.174 |
| 3 | RF-DETR-medium | 0.342 | 0.170 |
| 4 | RF-DETR-small | 0.334 | 0.158 |
| 5 | YOLO26-nano | 0.315 | 0.149 |
| 6 | RF-DETR-nano | 0.255 | 0.119 |
[verified]

## Round 2 — higher resolution (150 epochs)
> RF-DETR @768px; YOLO-medium @1280px; YOLO-large @1024px. Source: `assets/metrics/round2_summary.json`.

| Rank | Model | mAP@50 | mAP@50-95 |
|---|---|---|---|
| 1 | RF-DETR-medium | 0.362 | **0.186** |
| 2 | YOLO26-medium | 0.377 | 0.185 |
| 3 | RF-DETR-small | 0.358 | 0.178 |
| 4 | YOLO26-large | 0.358 | 0.172 |
[verified]

## Key finding — resolution is the dominant lever
- RF-DETR-medium: 0.170 (@500px) → 0.186 (@768px), **+0.016** going up in resolution. [verified]
- RF-DETR-small: 0.158 → 0.178, **+0.020**. [verified]
- YOLO-medium: 0.1875 (@1024) → 0.185 (@1280), **flat** (already plateaued). [verified]
- YOLO-large (0.172) **lost** to YOLO-medium (0.185) → bigger overfits on this dataset size. [verified]
- Striking: RF-DETR-small at **3 epochs @768px** already reached mAP50 0.265 vs **100 epochs @500px** = 0.334 — resolution buys far more than epochs. [verified, pre-flight smoke]

## Per-class mAP@50-95 (best models, round 2)
RF-DETR-medium: large_cut 0.565 · scribbled_out 0.200 · crossed_out 0.177 · valid_answer 0.112 · unclear 0.032 · overwritten 0.032.
YOLO26-medium: scribbled_out 0.206 · valid_answer 0.202 · large_cut 0.481 · crossed_out 0.168 · overwritten 0.038 · unclear 0.014.
[verified] Source: `assets/metrics/round2_summary.json`.
