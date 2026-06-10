# SPEC — Cancelled-Region Detector (production, cost-minimal)

**Status:** R&D → production · **Owners:** Rishav + 1 teammate · **Last updated:** 2026-06-03
**Related:** [README.md](README.md) · [CONCEPTS.md](CONCEPTS.md) · [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) · plan: `~/.claude/plans/foamy-churning-kernighan.md`

---

## 1. Objective

Train a **cheap object detector** that, given a photo of a handwritten exam page, draws labeled boxes around **cancelled / scribbled / problem regions** (6 types) so a grading UI can hide or flag them. The grading decision (keep / ignore / review) is a **rule lookup on the predicted type — no AI model needed for the decision.**

**Hard constraint:** minimize per-page inference cost. No VLM (Sonnet/Qwen/Gemini) at run time — frontier models are used **offline only** (labeling aid, evaluation gold).

**Deliverable:** the cheapest model that hits the accuracy bar, exported for cheap inference, plus the type→decision rule.

---

## 2. Scope

**In scope:** detect + classify the 6 cancellation/answer types as bounding boxes; map type → grading decision via a fixed rule; train/evaluate on the hand-labeled golden set.

**Out of scope (deliberately, for cost):** transcription/OCR of the text, intent reasoning by a model, any VLM at inference. The harder "implied cancellation" / "abandoned work" intent cases (no visible mark) are **routed to a human**, not solved by a cheap detector.

---

## 3. Architecture

```
exam page image
      │
      ▼
 cheap object detector  ──►  boxes + 1 of 6 types  (+ confidence)
      │
      ▼
 type → decision rule (pure lookup, no model)
      │
      ▼
 output: regions to HIDE / KEEP / send to a HUMAN
```

No VLM at inference. The whole run-time path is one small detector + a lookup table.

---

## 4. Classes & decision mapping

The 6 label classes (from the annotation contract) and the fixed rule:

| Class | What it looks like | Decision |
|---|---|---|
| `crossed_out` | one/few lines struck through text | **ignore_for_grading** (hide) |
| `large_cut` | a whole answer/block cancelled by one big X or sweeping diagonal | **ignore_for_grading** (hide) |
| `scribbled_out` | dense overlapping scribbles, illegible | **ignore_for_grading** (hide) |
| `overwritten` | new writing on top of old | **manual_review** (flag to human) |
| `unclear` | genuinely ambiguous | **manual_review** (flag to human) |
| `valid_answer` | the student's intended final answer | **keep_for_grading** |

The decision layer is a static dict; it is **not** trained.

> Confirm at Phase 0: the golden set uses `large_cut` (the friend's current schema). If any older labels still say `cancelled_work`, normalize to `large_cut`.

---

## 5. Dataset

- **Source:** `scratch_dataset_batch_002/priority_top_1000/` + the teammate's labels. ~**800–900** hand-labeled pages (final count TBD at inventory).
- **Unlabeled pool:** ~8,000 additional pages in the corpus — reserved for future pseudo-labeling (§8, future).
- **Per-item annotation contract** (`annotation.json`, example values):

```jsonc
{
  "has_problem_region": true,
  "regions": [
    {"label": "crossed_out", "box": [35, 324, 58, 364],
     "recommendation": "ignore_for_grading", "notes": ""}
  ],
  "label_options": ["crossed_out","large_cut","scribbled_out","overwritten","unclear","valid_answer"],
  "reviewer": "name", "notes": "",
  "image": {"file": "full_page.jpg", "width": 1110, "height": 893}
}
```
`box` = `[x1,y1,x2,y2]` in **original-image pixels**, top-left origin.

- **YOLO label format** (derived by the prep script): one `.txt` per image, each line `class cx cy w h` normalized 0–1. Clean pages → empty file (negatives).
- **Split:** by **submission** (`split_group_key` in `item.json`) so a student's pages never straddle splits (no leakage). **80 / 10 / 10** train/val/test. **Freeze the test split** (commit `split.json`) — it is the single judge for every model.

---

## 6. Models

| Role | Model | License | Why |
|---|---|---|---|
| **Bar (baseline)** | connected-components + gradient-boosted tree on hand features | n/a | The canonical *published* struck-out method (Chaudhuri 2017). CPU-only, minutes. Sets the score every detector must beat. |
| **Primary** | **RF-DETR** (N/S/M) | **Apache-2.0** | Best on small-custom-dataset fine-tuning (+~30% on a 200-img test); strong on occlusion/overlap (scribble-over-text). |
| **Comparison** | **YOLO26** (n/s/m) | **AGPL-3.0** ⚠️ | Fast, edge/CPU-friendly, best INT8 quantization. The cheap-deploy yardstick. |
| optional | D-FINE / LW-DETR | Apache-2.0 | transformer-detector cross-checks if time |

**Research notes baked in:**
- On the transfer benchmark (RF100-VL) RF-DETR/D-FINE beat YOLO by ~2–3 pts; RF-DETR won a small custom fine-tune by ~+30%.
- Transformer detectors **lose ~21% mAP to INT8**; CNNs (YOLO) lose ~2.5% → if final deploy is CPU/INT8, YOLO may reclaim the lead.
- **Licensing matters only at ship time**, not R&D. RF-DETR/D-FINE (Apache) are both accuracy leaders *and* license-clean; YOLO26 is AGPL (would need a paid Ultralytics license to ship closed-source).

---

## 7. Infrastructure (Modal)

- **Platform:** Modal (serverless GPU). Chosen over Vast.ai (login issues) — no SSH/driver setup, pay-per-second.
- **GPU:** L4 (24 GB, ~$0.80/hr) or A10G (24 GB, ~$1.10/hr) — matches the 24 GB plan. A100 only if needed.
- **Data:** uploaded once to a **Modal Volume** (persistent); training reads from it, writes weights/metrics back.
- **Auth:** `pip install modal && modal token new`.
- **Budget:** ~$0.25–$1.65 per run; full two-person program incl. re-runs ≈ **30–50 GPU-hours ≈ $30–50**. Requesting **$50** of credit (buffer). Modal's ~$30/month free tier may already cover much of it.

---

## 8. Experiment plan (phases)

**Phase 0 — inventory & prep (together, first).** Count labels + per-class box counts; finalize the class scheme (merge `overwritten`/`unclear` only if a class has <~30–50 examples). Convert to YOLO format, split by submission, **freeze the test split**. Render a few labels to sanity-check.

**Phase 1 — the bar.** Run the dumb baseline → score on the frozen test. This number is the bar.

**Phase 2 — detectors (parallel).**
- Person A → **RF-DETR** N/S/M, imgsz sweep, on the frozen split.
- Person B → **YOLO26** n/s/m, same split.
Both must clear the Phase-1 bar by a meaningful margin to be worth it.

**Phase 3 — shared checks.**
- **Synthetic pretrain:** pretrain on `synth_blots.py` data, fine-tune on real. *Synthetic-alone fails on real handwriting — only valid as pretrain + real fine-tune.*
- **Data-scaling curve:** train on 200/400/800 → plot mAP vs #labels → decides whether more labeling pays off.

**Phase 4 — decide & package.** Score all on the frozen test (overall mAP + **per-class**). Pick the **cheapest model within ~2–3 mAP of the best**. Export winner (ONNX), benchmark CPU latency, wire the type→decision rule.

**Future lever (deferred):** **pseudo-labeling** the ~8,000 unlabeled pages (semi-supervised) — strongest research-backed way to add data if the scaling curve shows we're still hungry.

---

## 9. Team split

- **Person A** — RF-DETR track (accuracy primary).
- **Person B** — YOLO26 track (cheap-deploy comparison).
- **Shared first:** Phase 0 prep + the Phase 1 baseline (the agreed bar).
- Both train on the **same frozen split** and score with the **same eval** for a fair comparison.

---

## 10. Evaluation

- **Metric:** mAP@0.5 and mAP@0.5:0.95, **plus per-class precision/recall/mAP** (rare classes are where it fails).
- **Judge:** the frozen test split only. Never tune on it.
- **Sentinel review:** eyeball predictions on known-hard pages (overlapping scribbles, large_cut, faint strikes).
- **Baseline gate:** a detector ships only if it beats the dumb baseline by a clear margin.

---

## 11. Definition of done

- [ ] Frozen test split committed; per-class counts documented.
- [ ] Baseline scored (the bar).
- [ ] RF-DETR + YOLO26 trained and scored on the frozen test, with per-class breakdown.
- [ ] Synthetic-pretrain and data-scaling results recorded in `EXPERIMENT_LOG.md`.
- [ ] Winner chosen by the cost-first rule; exported (ONNX) with CPU latency measured.
- [ ] Type→decision rule implemented and spot-checked on sample pages.

---

## 12. Files

| File | Status | Purpose |
|---|---|---|
| `scripts/prepare_yolo_b002.py` | exists | annotation.json → YOLO format + submission split + per-class report (`--mode multi`) |
| `scripts/baseline_cv.py` | **new** | connected-components + gradient-boosted-tree baseline → boxes+types, CPU-only |
| `scripts/train_detector.py` | **new** | model-agnostic trainer (RF-DETR / YOLO26), tidy run dirs |
| `scripts/eval_detector.py` | **new** | score on frozen test, per-class mAP table, render predictions |
| `scripts/synth_blots.py` | exists | synthetic strikethrough generator (pretrain experiment) |
| `scripts/modal_train.py` | **new** | Modal wrapper: Volume + GPU function to run the above on Modal |

---

## 13. Risks & open items

- **Final class scheme** — confirm `large_cut` vs legacy `cancelled_work`; decide on thin classes (`overwritten`, `unclear`) at Phase 0.
- **Rare-class sparsity** — too few examples → model weak on those types; may collapse or accept weakness.
- **Synthetic transfer** — synthetic-only does not generalize; use only as pretrain.
- **Quantization vs license tension** — best CPU/INT8 model (YOLO) is AGPL; best Apache models (RF-DETR/D-FINE) quantize worse. Resolve at deploy time per real hardware.
- **Label location/merge** — confirm where the teammate's labels land and merge cleanly with the priority set.

---

## 14. References

- Chaudhuri & Adak 2017 — struck-out text detection (CC + SVM features + graph stroke + inpainting). *Pattern Recognition.*
- Zhong et al. 2025 — Struck-Out Handwritten Word Detection & Restoration for **answer-script evaluation** (closest paper to this task).
- Shonenkov et al. 2021 — HandWritten Blots / StackMix synthetic augmentation (arXiv 2112.07395).
- RF-DETR (Roboflow, Apache-2.0) — RF100-VL small-custom-dataset benchmark.
- SMHD — Student Messy Handwritten Dataset, RMIT (CC-BY-NC-4.0, research/pretrain only).
- Semi-supervised detection: Soft Teacher, PseCo, LabelMatch (low-label-regime gains).
