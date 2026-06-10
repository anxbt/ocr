# 05 · Production Roadmap (summary)

Full document: `assets/source_docs/ROADMAP.md`. Core principle: **error costs are asymmetric** — missing a cancellation is cheap (grader ignores struck work); hiding a *valid* answer is dangerous (wrong grade). So optimize for **precision on auto-hide + abstain when unsure**, not raw recall.

## Phase A — Safe v1 (≈1–2 wks)
- **A0** Inventory + dedup the unlabeled pool; label-quality audit. *(Replaces the unverified pool figure with a real count.)*
- **A1** Full-resolution (1024px) + production-augmentation training run (~$40). *(Resolution is the proven lever; aug = robust to real uploads + regularization.)*
- **A2** Product-metric eval: valid-answer-hidden rate (≈0), auto-hide rate, manual-review volume.
- **A3** Precision-first decision policy + abstain (per-class thresholds; overwritten/unclear → manual_review). *(Makes a mediocre model safe + useful today.)*
- **Gate:** valid-answer-hidden ≈ 0 on frozen test + meaningful auto-hide coverage.

## Phase B — Close the gap (≈2–4 wks)
- **B1** Pseudo-label the inventoried unlabeled pool (strong classes, high-confidence only).
- **B2** Targeted labeling of weak classes (active learning); likely **drop `unclear` as a detector class** → policy bucket.
- **B3** Deploy: ONNX/TensorRT, GPU batch service, deskew/resize preprocess, calibration, monitoring, model registry + frozen-test gate, human-review queue.
- **B4** Pilot: **shadow mode** (log what it *would* hide, zero risk) → assistive mode.
- **Gate:** low override rate, ~0 valid-answer-hidden incidents, positive grader feedback.

## Phase C — Scale + flywheel (ongoing)
- **C1** Data flywheel: grader overrides → labels → periodic retrain (gated on frozen test).
- **C2** Drift monitoring + retrain cadence.
- **C3** Frozen-test discipline + growing golden hard-set.
- **C4** Cost/latency at scale (batching; INT8 only after testing — RF-DETR loses more to INT8).
- **C5** (optional) cheap 2nd-stage or small VLM **only on the low-volume manual_review queue.**
