# Research

Full source material for research done on this project. Distilled, decision-ready versions live in `../knowledge_base/`; this folder holds the complete/raw outputs.

## Grounding
Citations are arXiv IDs as surfaced by research agents. Runs marked "lean" had no separate adversarial citation-verify pass - spot-check sources before heavy reliance.

## Contents
| Path | What |
|---|---|
| `confidence_calibration/01_recommended_plan.md` | Synthesized plan: per-class isotonic calibration + conformal (CRC/RCPS/LTT) threshold for reliable masking. |
| `confidence_calibration/reading_list.md` | arXiv citations + tooling. |
| `confidence_calibration/raw/rfdetr_calibration_research_full.txt` | Full unedited workflow output (3 agents + synthesis). |
| `_archive/` | Stopped/superseded runs (kept for the record). |

## Runs log
| Date | Topic | Mode | Status | Output |
|---|---|---|---|---|
| 2026-06-06 | RF-DETR confidence calibration + conformal thresholding | lean (3 research + 1 synth, ~150k tok) | done | confidence_calibration/ |
| 2026-06-05 | Broad VLM confidence (5 tracks) | broad | stopped by user, no output | _archive/ |

## Headline finding
Make RF-DETR's confidence reliable with **per-class isotonic regression** (score-only, no retraining; best for DETR-family), then set the masking threshold with **conformal risk control** (CRC -> RCPS/LTT for a provable tail bound) so valid-answer-hidden rate is provably near zero. Skip temperature scaling.
