# 01 · Data

## Labeled golden set
- **1,543** raw labeled pages → **1,494 unique** after md5 dedup. [verified]
  - Source: `data/manually_bbox_data/manifest.csv` (built by `scripts/normalize_hand_bbox.py`).
- Came from **4 reviewer batches** (raw page counts): `ageebs_crosschecked_final` 432 · `annotated_training_1501_2045` 487 · `annotated_training_amar_0001_1000-o-424-reviewed` 424 · `reviewed_anubrat_..._Partial_200` 200. [verified]
- 49 exact-duplicate copies removed (md5); `is_primary` flag in manifest marks the 1,494 unique. [verified]

## Class distribution (boxes, over the 1,494 unique set)
| Class | Boxes |
|---|---|
| scribbled_out | 2,978 |
| crossed_out | 1,167 |
| valid_answer | 944 |
| overwritten | 333 |
| large_cut | 275 |
| unclear | 117 |
| **Total** | **5,814** |
[verified] Source: `scripts/prepare_yolo_manual.py` run output.

## Frozen split
- **1,195 train / 149 val / 150 test**, seed 42, split per-image (no per-submission key available in the golden annotations → per-image fallback; exact dups removed first so no leakage). [verified]
- Source: `data/yolo_manual/split.json`.

## Annotation schema (per image)
```json
{"has_problem_region": true,
 "regions": [{"id":"...","label":"crossed_out","box":[x1,y1,x2,y2],
              "recommendation":"ignore_for_grading|manual_review","notes":""}]}
```
`box` = pixel coords, top-left origin. Source: `data/manually_bbox_data/annotations/*.json`.

## Unlabeled pool (for future pseudo-labeling) — HONEST ACCOUNTING
The earlier "~8,000 unlabeled pages" figure was **inherited from SPEC/plan and never verified; it is retracted.** [unverified→corrected]

Disk scan this session (jpg counts):
| Folder | jpgs | Note |
|---|---|---|
| scratch_dataset_batch_001_clean_mapped-detailed | 1,711 | batch_001, one processing stage |
| scratch_dataset_batch_001_improved | 1,492 | batch_001, another stage (likely overlaps above) |
| scratch_dataset_batch_002 | 2,680 | includes priority_top_1000 (source of some labeled data) + extended_1377 |
| MCQ Dataset | 5,857 | CROPS from a different pipeline — wrong modality, excluded |
| SMHD-forms | 520 | external research dataset, excluded |

**Genuine unlabeled, same-distribution, deduped pool: [unverified] — likely ~3,000–5,000 full pages.** Must run an md5 dedup + subtract labeled pages before relying on this. Source: disk `find` scan 2026-06-05.

## Data locations
- Labeled (normalized): `data/manually_bbox_data/` (images/, annotations/, manifest.csv)
- YOLO format + frozen split: `data/yolo_manual/`
- On Modal volume `exam-detector-vol`: `/yolo_manual` + derived `/coco_manual` (for RF-DETR)
