# 06 · Decisions & Rationale + Corrections Log

## Key decisions
| Decision | Why | Rejected alternative |
|---|---|---|
| RF-DETR over YOLO | Small-data fit; still improving with resolution; Apache license (ship-safe) | YOLO — near-tie now but plateaued + AGPL (kept as CPU/edge fallback) |
| Detector + rule, no VLM at inference | ~1¢/1,000 pages vs ~1,000× for a VLM | VLM-per-page (too expensive at scale) |
| Precision-first + abstain | Hiding a valid answer is dangerous; missing a cancellation is cheap | Recall-maximizing (would hide valid answers) |
| Drop `unclear` as a detector class | 0% recall, 19 examples — structurally unlearnable → policy bucket | Keep training it (wastes effort, adds risk) |
| Pseudo-label strong classes only | Avoids amplifying the model's blind spots | Pseudo-label everything (reinforces bias) |
| Shadow-mode pilot | Confirms safety with zero live risk | Straight to live hiding (risks wrong grades) |
| Compress-aug in training | Real uploads are compressed; train on the degraded condition | Train clean only (train/serve mismatch) |

## Corrections log (honesty trail)
- **"~8,000 unlabeled pages" RETRACTED.** Inherited from SPEC/plan, never verified. Real deduped pool is [unverified], likely ~3–5k. Source: disk scan 2026-06-05.
- **RF-DETR resolution must be a multiple of 32.** A 784px run failed; switched to 768px. [verified]
- **Class-id offset = 1** (preds 0-indexed vs GT category_id 1-indexed) — resolved empirically so per-class numbers are valid. [verified]
- **YOLO @1280 hit CUDA OOM** with auto-batch; fixed with explicit `batch=8` above 1024px. The yolo26m@1280 number is mildly unreliable due to that instability. [verified]
- **mlflow conflict:** `rfdetr[train,loggers]` pulled mlflow, which crashed YOLO's auto-logging; disabled it in `train_yolo`. [verified]
- **Compression fear was milder than expected** (~2–4% drop, not catastrophic) — see `04`. [verified]
