# 08 · Open Questions, Unverified Items & Risks

## Must-verify before relying on (tagged [unverified] elsewhere)
1. **Unlabeled pool size** — run md5 dedup across scratch batches, subtract labeled pages, exclude MCQ crops/SMHD. Current estimate ~3–5k is unconfirmed.
2. **Label quality** — 4 reviewers built the set; no inter-annotator agreement measured. Label noise caps achievable accuracy; some "misses" may be label errors. Audit ~50–100 pages.
3. **Spend to date (~$15–25)** — estimate, not a billed figure. Check Modal dashboard for the real number.
4. **Full-resolution (1024px) result** — predicted to push RF-DETR clearly ahead; not yet run. This is the $40 ask.

## Risks
- **Dangerous error = hiding a valid answer.** Mitigation: precision-first policy + abstain + shadow-mode pilot (see roadmap).
- **Rare classes never work** (`unclear` 0%, `overwritten` 17%). Mitigation: route to humans, don't force the detector.
- **Distribution shift** in production (new schools/paper/pens). Mitigation: monitoring + retrain cadence.
- **RF-DETR INT8 quantization** loses more accuracy than CNNs — measure before deploying quantized.
- **Detached overnight Modal runs**: `modal run --detach` only guarantees the last job survives a full client disconnect; mitigate with checkpoints (RF-DETR every 10 epochs) + resume.
- **Pseudo-label bias amplification** — won't help blind-spot classes; use conservative thresholds + human-verified slice.

## Recommended immediate next step
Run **A0 inventory + dedup** of the unlabeled pool (replace the [unverified] figure), then the **A1 full-resolution + augmentation run** with the **A2 product-metric eval**.


---

## Immediate next step (2026-06-06): build RF-DETR confidence calibration
Per `06_confidence_calibration.md`: dump per-prediction `(score, class, TP/FP)` on the val set, draw the reliability diagram + ECE, fit per-class Platt/isotonic, and emit the calibrated threshold for the target false-positive rate. Cheap (one short GPU dump + local CPU fitting). This is what makes a masking threshold reliable - the current priority.
