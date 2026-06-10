# Knowledge Base - Cancelled-Region Detector

**Last updated:** 2026-06-06 - **Current focus:** RF-DETR confidence calibration (reliable masking threshold)

Project-local context store. Raw artifacts (images, weights) live in `../runs/` and `../handoff/assets/`; source-of-truth numbers in `metrics/`.

## Grounding convention
Claims tagged **[verified]** (measured) or **[unverified]** (estimate/inherited). Numbers trace to `metrics/*.json` or a named script.

## Files
| File | Contents |
|---|---|
| `01_project_context.md` | Goal, no-VLM constraint, production-system relationship |
| `02_data_and_stats.md` | Datasets, counts, frozen split, class distribution, unlabeled-pool accounting |
| `03_methodology.md` | Architecture (detector+policy), RF-DETR vs YOLO, Modal infra |
| `04_results_benchmarks.md` | Round-1 & Round-2 metrics (per-model, per-class) |
| `05_evaluation_findings.md` | 150-image test eval, per-bucket misses, compression, MCQ verdict |
| `06_confidence_calibration.md` | Make confidence reliable - RF-DETR calibration recipe + black-box-VLM methods + conformal |
| `07_policy_safety_shadow.md` | Cost-asymmetry, precision-first+abstain, offline-eval vs shadow-mode, review flywheel |
| `08_roadmap.md` | Production roadmap (Phases A/B/C); full doc in `../ROADMAP.md` |
| `09_v2_roadmap_analysis.md` | Teammate's roadmap_v2 - gates/falsifiability, comparison |
| `10_decisions_and_corrections.md` | Decisions + rationale; honesty corrections (incl. "8k" retraction) |
| `11_scripts_reference.md` | Each script + reproduce commands |
| `12_open_questions_risks.md` | Unverified items, risks, next steps |
| `metrics/` | Source-of-truth JSONs |

## One-line state
Working RF-DETR proof-of-concept (~0.19 mAP, ~54% test recall) [verified]; not production-ready; next = calibrate confidence + precision-first policy to safely help the production VLM.
