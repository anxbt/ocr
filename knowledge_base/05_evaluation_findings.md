# 04 · Evaluation Findings (RF-DETR-medium on the frozen 150-page test set)

Method: predict on all 150 test pages, match predicted boxes to hand-labeled ground-truth boxes at **IoU ≥ 0.5** (greedy, highest-confidence first). TP = matched, FP = pred matched nothing, FN = GT box with no match (a MISS). GT source = COCO test annotations derived from the same hand-labeled JSON.

## A. Class-agnostic accuracy (clean images)
Source: `assets/metrics/rfdetr_m_clean.json`. (570 GT boxes across 150 pages.) [verified]

| Confidence | Precision | Recall | Miss rate | FP / page |
|---|---|---|---|---|
| 0.25 | 0.45 | 0.626 | 0.374 | 2.91 |
| 0.40 | 0.733 | 0.428 | 0.572 | 0.59 |

Read: the classic precision/recall tradeoff. Catch 63% with ~3 false boxes/page, or be 73% precise but miss 57%. Mediocre — proof-of-concept, not production.

## B. Compression robustness (phone→S3 sim: downscale to 800px + JPEG quality 35)
Source: `assets/metrics/rfdetr_m_degraded.json`. [verified]

| Metric (conf 0.25) | Clean | Compressed | Drop |
|---|---|---|---|
| Recall | 0.626 | 0.605 | −2% |
| Precision | 0.450 | 0.417 | −3% |
| FP/page | 2.91 | 3.22 | +0.3 |

**Only ~2–4% drop — model is robust to compression.** Reason: RF-DETR internally downscales inputs to ~768px anyway, so compressing to 800px ≈ its operating resolution. Would only bite at extreme compression. Visual proof: `assets/predictions/sidebyside_*` and the compare panels.

## C. Per-bucket miss analysis (class-AWARE, conf 0.25, IoU 0.5)
Source: `assets/metrics/rfdetr_m_perclass.json` + `rfdetr_m_misses.json`. Class-id offset auto-resolved = 1 (preds 0-indexed) → numbers reliable. [verified]

| Bucket | GT boxes | Detected | Recall | Miss rate |
|---|---|---|---|---|
| large_cut | 26 | 19 | 73% | 27% |
| scribbled_out | 282 | 174 | 62% | 38% |
| crossed_out | 121 | 68 | 56% | 44% |
| valid_answer | 74 | 38 | 51% | 49% |
| overwritten | 48 | 8 | 17% | 83% |
| unclear | 19 | 0 | **0%** | **100%** |
| **Total** | **570** | **307** | **54%** | **46%** |

**Failure pattern: small + rare = missed.** `unclear` (0%) and `overwritten` (17%) fail because they are tiny in-place marks AND the rarest classes. Visual: `assets/predictions/misses/` (missed boxes in RED, detected in GREEN).

## D. MCQ dataset — verdict: do NOT evaluate the model on it
Investigated `~/Downloads/MCQ Dataset/mcq_dataset_intern_safe` (5,857 crops, 5,685 cases). It is a **grading-audit dataset** (whether an OCR+grader scored answers correctly), NOT cancellation-region data:
- **Zero ground-truth labels** — all 9 `label_*` columns empty (an intern-labeling task).
- Labels it's designed for (selected_option, grading_correct, intent) **don't match our 6 cancellation classes.**
- Pre-cropped snippets, not full-page scans → different input distribution.
**Task mismatch → no valid evaluation.** It can only be *applied to* (pre-flag cancellations as an aid), not *tested against*. Source: Explore-agent investigation 2026-06-05.

## Visual evidence (in assets/predictions/)
- `sidebyside_*.jpg` — YOLO vs RF-DETR on the same test pages.
- `compare/*.jpg` — 3-panel: hand-labels | model-clean | model-compressed.
- `misses/*.jpg` — 18 pages with missed GT boxes in RED.
