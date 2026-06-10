# RF-DETR Confidence Calibration - Recommended Plan

Synthesized output of the lean 3-agent research run (2026-06-06). Full raw output: `raw/rfdetr_calibration_research_full.txt`. Also lives (distilled) in `../../knowledge_base/06_confidence_calibration.md`.

## Deep-research result (2026-06-06): recommended, citation-backed approach
Source: lean 3-agent research run + synthesis (run wf_e55a87d9). Citations are arXiv IDs as surfaced by the agents - spot-check before heavy reliance (this lean run had no separate adversarial verify phase).

### Headline: two post-hoc, score-only stages (no retraining)
**Stage 1 - Calibrate with per-class ISOTONIC regression.**
- For DETR-family detectors, post-hoc isotonic is the strongest score-only calibrator and even beats train-time methods (ECCV 2024: Deformable-DETR + isotonic beat Cal-DETR by >7 D-ECE on COCO). Monotone -> preserves ranking -> a downstream threshold stays meaningful. Needs only final 0-1 scores.
- Use Platt/logistic for small/rare classes (large_cut, overwritten) where isotonic overfits into a jagged step.
- **Skip temperature scaling** - needs logits we may not have, and is the weakest detection calibrator in every cited benchmark.

**Stage 2 - Set the threshold WITH a guarantee (conformal). Do NOT skip.**
- Calibration makes "0.8 ~ 80% precision" interpretable but gives NO guarantee on false positives. "Provably keep valid-answer-hidden near zero" is a RISK-CONTROL problem.
- Use **Conformal Risk Control (CRC)** to pick the threshold (closed form: smallest lambda with (n/(n+1))*mean_cal_loss + B/(n+1) <= alpha). Upgrade to **RCPS** or **Learn-then-Test (LTT)** for a high-probability tail bound P(rate <= alpha) >= 1-delta - recommended for high-stakes student grading. Use LTT/SeqCRC if the FP-vs-threshold curve is non-monotone (NMS/matching artifacts).

### Recipe (refines the "(A) RF-DETR" recipe above)
0. Splits: calibration set disjoint from anything used to pick weights/epoch; frozen test untouched till the end.
1. Matched set: run RF-DETR on the calibration split, keep **post-NMS** detections (DETR scores are over-dispersed; calibrate kept detections, not raw queries - 2412.01782); label TP/FP by IoU>=0.5 **per class**; output (score, class, box, TP/FP).
2. Reliability diagram + **D-ECE** (deviation of empirical PRECISION from confidence - NOT classification accuracy) per class; optionally box-conditioned D-ECE (location/size).
3. Fit **per-class isotonic** (Platt for rare classes).
4. Threshold via **CRC** (E[rate]<=alpha) -> **RCPS/LTT** for a tail bound; define the loss on the real cost (box overlaps a valid_answer, weighted by area). **SeqCRC (2505.24038)** is the DETR blueprint (sequentially calibrate confidence + localization + class thresholds).
5. Confirm on frozen test: report D-ECE, realized valid-answer-hidden rate (<=alpha), masking coverage. Optional abstain band -> human (Calibrated Selective Classification, 2208.12084).

### Tooling
- **github.com/fiveai/detection_calibration** - ECCV-2024 official; isotonic/Platt on scores, IoU matching, D-ECE/LaECE/AP. `DetectionCalibration(val_ann,test_ann).fit(val_dets, calibrator_type='isotonic_regression')`.
- **github.com/EFS-OpenSource/calibration-framework** (netcal) - reliability diagrams, `ECE(detection=True)`, box-conditioned calibrators.
- **sklearn IsotonicRegression** - minimal fallback. Conformal (CRC/LTT): implement directly (no turnkey lib for our loss).

### Pitfalls
per-class not pooled - no leakage (calibration split disjoint; test untouched) - calibrate post-NMS not raw queries - fix+document IoU=0.5 (changes TP/FP) - rare classes -> Platt not isotonic - non-monotone FP curve -> LTT/SeqCRC - enough matched boxes for small alpha - drift across exam batches breaks exchangeability (re-fit per cohort, monitor D-ECE as a drift alarm) - expectation (CRC) vs tail (RCPS/LTT): for hiding student answers prefer the tail bound.

### Reading list (arXiv - spot-check before relying)
- On Calibration of Object Detectors: Pitfalls, Evaluation and Baselines (ECCV 2024; isotonic > Cal-DETR): https://arxiv.org/abs/2405.20459
- Object-Level Calibration / DETR over-dispersion: https://arxiv.org/abs/2412.01782
- Conformal Risk Control (CRC): https://arxiv.org/abs/2208.02814
- RCPS (Risk-Controlling Prediction Sets): https://arxiv.org/abs/2101.02703
- Learn-then-Test (LTT): https://arxiv.org/abs/2110.01052
- Sequential Conformal Risk Control for detection (SeqCRC, incl. DETR): https://arxiv.org/abs/2505.24038
- Calibrated Selective Classification: https://arxiv.org/abs/2208.12084
