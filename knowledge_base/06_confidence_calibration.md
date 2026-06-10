# 06 - Confidence Calibration (make a threshold mean something)

## The core problem
A raw model confidence is NOT a probability. "0.8" does not mean "80% likely correct" - models are usually miscalibrated. Thresholding the raw score directly is why it feels ambiguous. Calibration builds a small map `raw_score -> true_probability` so a threshold behaves predictably.

## Two very different cases
### (A) RF-DETR detector confidence - EASY, our current focus
Tractable because: (1) inference is **deterministic** (same image -> same boxes/scores), and (2) we **have ground-truth labels**. Post-hoc calibration, no GPU retraining.

**Recipe:**
1. Run RF-DETR at low threshold (0.05) on the **val** set (keep test frozen). Match each predicted box to GT (IoU>=0.5, same class) -> label each prediction correct(TP)/wrong(FP). Now you have `(score, was_right)` pairs.
2. Measure miscalibration: bin by score, compute actual fraction correct per bin -> **reliability diagram** (diagonal = perfect; below = overconfident). Summarize with **ECE** (expected calibration error).
3. Fit a calibration map **per class**: **Platt scaling** (logistic, safe with limited data) or **isotonic regression** (flexible, needs more data).
4. Threshold on the **calibrated** score for the target false-positive rate (where valid-answer-hidden ~ 0).
5. Confirm once on the frozen test.

**Honest caveat:** calibration makes the score **trustworthy**, not the model **more accurate**. Recall still needs data/resolution work.

Status: recipe defined, **NOT yet built** - this is the immediate next concrete step.

### (B) Production VLM confidence - HARD (parked, for context)
Black-box API (no logits), non-deterministic. Methods: self-consistency / sampling-agreement; verbalized confidence + recalibration; verifier/critic pass; ensembling. Harder; not our current focus.

## Conformal prediction (the rigorous answer, works black-box)
Don't trust the raw score at all. On a labeled calibration set, find the **threshold that provably bounds the error rate** to a chosen target (e.g. 1%) on the auto-accepted subset, abstaining on the rest -> human. Turns a noisy score into a **guaranteed error rate**. This is the principled way to "set a threshold that avoids false positives," and it works on RF-DETR scores too.

## The reframe
Stop trying to make the number honest; build a layer that converts a noisy score into a known error rate via **calibration + conformal + abstain**. Deterministic enough = a known error rate, not a vibe.


---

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


---

## Build result (2026-06-07): calibration + Bentkus-RCPS, RUN ON OUR DATA [verified - runs/calib/]
Implemented in `scripts/calibrate_rfdetr.py`, run on the frozen split (149 val / 150 test pages).
- Calibration: per-class **isotonic** (scribbled_out, crossed_out) + **logistic** (large_cut); reliability curves hug the diagonal (`runs/calib/reliability_*.png`). `overwritten`/`unclear` hard-routed to review (not calibrated).
- Threshold: **Hoeffding-Bentkus** RCPS upper-confidence bound (tight when empirical harm ~ 0).
- **Certified operating points (95% confidence):**
  | guaranteed valid-answer-hidden | calibrated threshold | test coverage | empirical test harm |
  |---|---|---|---|
  | <= 2% | 0.54 | 24% | 0.11% |
  | <= 3% | 0.45 | 28% | 0.11% |
  | <= 5% | 0.27 | 46% | 0.94% |
- **alpha=1% NOT certifiable with 149 pages** (rule-of-three needs ~300+). Tightest certifiable = **2.0%**.
- Bentkus tightened the certifiable bound **5x vs Hoeffding** (10% -> 2%).
- Coverage ceiling = detector recall (calibration cannot add coverage the model lacks).
Artifacts: `runs/calib/{report.md, policy.json, calibrators.pkl, reliability_*.png, harm_coverage_curve.png}`.
