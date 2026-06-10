# OCR Noise Masking Research: Scribble / Cross-out / Large-cut Region Detection

**Date:** 2026-06-04  
**Scope:** Choose two low-cost, high-accuracy approaches for detecting regions that should be hidden from downstream OCR / grading in handwritten student answer sheets.  
**Output target:** Give two developers separate methods to prototype on the current ~1k+ annotated data before committing a full annotation team.

---

## 0. Direct Recommendation

Run **two parallel prototypes**:

1. **Method A — High-resolution supervised detector:** fine-tune **RF-DETR-S/M/L** on existing bounding boxes, using tiled / sliced high-resolution training and inference. Output boxes in original pixel coordinates; mask only the three canonical mask categories: `crossed_out`, `scribbled_out`, and `large_cut`.  
   - Best first bet for production because it directly matches current labels: boxes around `crossed_out`, `large_cut`, and `scribbled_out` regions.
   - Prefer **RF-DETR** over Ultralytics YOLO for a commercial product because RF-DETR has Apache-designated code/weights, while Ultralytics says its trained YOLO models fall under AGPL-3.0 by default unless you have Enterprise licensing.

2. **Method B — Candidate-proposal + pretrained crop classifier cascade:** generate many high-recall candidate regions with classical document-image processing, then classify each crop with frozen / lightly fine-tuned **DINOv2** or a small CNN.  
   - Best second bet because it is more data-efficient when labels are scarce, preserves detail for tiny cross-outs, can run cheaply on CPU/GPU, and gives interpretable failure modes.
   - The key risk is proposal recall: if the candidate generator misses a scribble/cut, the classifier cannot recover it.

**Do not start with pure semantic segmentation as the main experiment.** You mostly have bounding boxes, not true pixel masks. Segmentation can be added later via RF-DETR-Seg / Mask R-CNN / SAM2-assisted pseudo-masks if box masking hides too much valid answer text.

---

## 1. Local Dataset Grounding

From local files inspected in this workspace:

- `scratch_dataset_batch_002/DATASET_AUDIT.json`
  - 2,377 candidate pages selected from 9,100 unique corpus pages.
  - Split rule: group by `item.json.split_group_key` / submission, not by individual page, to avoid same-submission leakage.
  - Gemini question boxes use `[y1,x1,y2,x2]` normalized 0–1000.
- Actual annotation files use pixel boxes: `[x_min, y_min, x_max, y_max]` in exported image coordinates.
- `scratch_dataset_batch_002/priority_top_1000` local annotation summary:
  - 1,000 annotation files.
  - 424 files have regions; 576 are still `has_problem_region: null`, so do **not** treat null as clean negatives.
  - 1,700 total boxes:
    - `scribbled_out`: 948
    - `crossed_out`: 307
    - `large_cut`: 106
    - `overwritten`: 20
    - `unclear`: 55
    - `valid_answer`: 264
  - Canonical maskable boxes under the corrected policy: 1,361 (`scribbled_out` + `crossed_out` + `large_cut`).
  - Canonical non-mask/review boxes: 339 (`valid_answer` + `overwritten` + `unclear`).
  - Legacy recommendation counts, **not** the masking authority:
    - `ignore_for_grading`: 1,381
    - `keep_for_grading`: 264
    - `manual_review`: 55
  - Median box size: ~93 px wide × 45 px high.
  - Median box area: ~0.29% of page area.
- `scratch_dataset_batch_002/anubrat-priotrity_top_1000=0218-0630` export summary:
  - 303 annotated images, 1,081 boxes.
  - Canonical maskable boxes under the corrected policy: 938 (`scribbled_out`: 503, `crossed_out`: 380, `large_cut`: 55).
  - Canonical non-mask/review boxes: 143 (`valid_answer`: 95, `overwritten`: 24, `unclear`: 24).
  - Legacy recommendations: `ignore_for_grading`: 962; `keep_for_grading`: 95; `manual_review`: 24.
  - Median box area: ~0.215% of page area.

**Implication:** This is a **small-object detection** problem on high-resolution pages. If full pages are resized to 640×640 without tiling, many marks will be only a few pixels. That will cap recall.

---

## 2. Label Policy: Optimize for Pipeline Outcome, Not Pretty Taxonomy

For the first training sprint, use the **region category** as the masking authority. The pipeline should mask **only**:

- `crossed_out`
- `scribbled_out` / “scribbled”
- `large_cut`

Do **not** auto-mask `overwritten`, `unclear`, `valid_answer`, or any other category. If an older annotation has `recommendation: "ignore_for_grading"` on a non-mask category, treat that as data requiring review/remapping, not as an automatic mask instruction.

### Training label mapping

| Annotation | Training role |
|---|---|
| `crossed_out`, `large_cut`, `scribbled_out` | Positive `mask_region` |
| `valid_answer` | Hard negative / optional `do_not_mask` class |
| `overwritten`, `unclear`, any other category | Non-mask review / optional `do_not_mask` or `review_region`; never auto-mask |
| `has_problem_region: null` | Unknown, not clean negative |

### Recommended first ablations

- **Ablation 1:** one-class detector: `mask_region` only, built from `crossed_out`, `scribbled_out`, and `large_cut`. Use the rest of the page as background.
- **Ablation 2:** two-class detector: `mask_region` and `do_not_mask`. At inference, mask only `mask_region`. This may reduce false masks over final answers because `valid_answer`, `overwritten`, and `unclear` boxes become explicit non-mask examples.
- **Ablation 3:** class-specific detector: `scribbled_out`, `crossed_out`, `large_cut`, plus non-mask/debug classes such as `overwritten`, `unclear`, and `valid_answer`. At inference, mask only the first three classes.

---

## 3. Acceptance Criteria

The model is only worth adding if it improves the full OCR/grading pipeline. Evaluate in this order:

### Region-level metrics

1. **Mask-category recall / coverage:** percentage of ground-truth `crossed_out`, `scribbled_out`, and `large_cut` area covered by predicted mask after padding. Target: >95% on obvious cases.
2. **False-mask-over-non-mask:** predicted mask area intersecting `valid_answer`, `overwritten`, `unclear`, or other non-mask boxes divided by non-mask area. Target: <1–2% for auto-mask; above that should route to manual review.
3. **Small-object AP / AR:** report AP/AR separately for boxes below 0.5% page area.
4. **Manual-review rate:** uncertain predictions should be low enough not to kill throughput. Start target: <5% pages.

### Pipeline metrics

Run Gemini Flash OCR / current OCR on the same held-out pages:

- Original image.
- Masked image.
- Masked image with low-confidence model output excluded.

Accept the method only if masked OCR reduces “poisoned” transcripts and downstream grading mistakes without deleting final answers. Region mAP alone is not enough.

### Split discipline

- Split by `split_group_key` / submission, not image.
- Stratify by tenant and page size if possible.
- Freeze a test set before tuning thresholds.
- Keep `unclear` examples in a separate audit set.

---

## 4. Method A — RF-DETR High-Resolution Object Detector

### Summary

Fine-tune a real-time object detector on current bounding boxes. Use tiled training/inference so small scribbles are not destroyed by page resizing. This is the cleanest path from current labels to production coordinates.

### Model choice

**Primary:** RF-DETR-S or RF-DETR-M for first sprint; RF-DETR-L if GPU memory allows and latency is still acceptable.  
**Fallback baseline:** YOLO11s/m only if legal/licensing is acceptable for your company.  
**Later mask upgrade:** RF-DETR-Seg or SAM2 refinement if rectangle masks hide too much valid text.

Why RF-DETR:

- RF-DETR is a real-time transformer detector / segmenter built on a DINOv2 backbone and supports detection + instance segmentation in one API.
- The RF-DETR docs/GitHub list Apache 2.0 for the open-source package and Apache-designated weights up to detection Large; XL/2XL are PML 1.0.
- RF-DETR supports custom dataset fine-tuning in COCO or YOLO format with a `train()` call.
- Compared with Ultralytics YOLO, RF-DETR avoids an immediate AGPL/Enterprise-license concern for proprietary deployment.

### Data preparation

1. Export annotations to COCO detection format:
   - `images`: full page paths and dimensions.
   - `annotations`: boxes in `[x,y,width,height]`.
   - `categories`: start with `mask_region` and optionally `do_not_mask`.
2. Filter labels:
   - Positive: `label in {"crossed_out", "scribbled_out", "large_cut"}`.
   - Hard negative / second class: `label in {"valid_answer", "overwritten", "unclear"}` and any other reviewed non-mask labels.
   - Hold out ambiguous/review labels from first training run if the category cannot be confidently mapped to mask vs non-mask.
3. Split by `split_group_key`, preserving tenant distribution.
4. Add negative pages only if manually reviewed as clean. Do not use `has_problem_region: null` as clean.

### Small-object strategy

Because median target boxes are ~0.2–0.3% of page area:

- Train with full images **plus** crops / tiles.
- Use 896–1280 px tile size with 15–25% overlap.
- Preserve original aspect ratio where possible.
- During inference, run:
  1. Full-page detector pass for `large_cut` / big X regions.
  2. Tiled detector pass for small scribbles / crossed-out inline marks.
  3. Merge with NMS / weighted-box fusion.

This is source-backed by SAHI: small objects have few pixels and lack detail after global resizing; slicing improved AP in their experiments and slicing-assisted fine-tuning improved further.

### Augmentation

Use realistic document augmentations:

- Rotation ±2–4°.
- Brightness/contrast/gamma, JPEG compression, blur, shadows.
- Random crop/scale, but ensure positives stay visible.
- Synthetic strikethrough/scribble overlays on clean handwriting regions:
  - horizontal line, double line, diagonal, X, wave, zigzag, dense scratch.
  - Use these as augmentation, not replacement for real labels.

### Training recipe

Start with:

```python
from rfdetr import RFDETRMedium
model = RFDETRMedium()
model.train(
    dataset_dir="<COCO_OR_YOLO_DATASET>",
    epochs=100,
    batch_size=4,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="runs/rfdetr_noise_mask_m"
)
```

Practical sweep:

| Run | Model | Input strategy | Label strategy | Goal |
|---|---|---|---|---|
| A1 | RF-DETR-S | full page only | `mask_region` from `crossed_out`/`scribbled_out`/`large_cut` | sanity baseline |
| A2 | RF-DETR-S/M | full + tiles | `mask_region` only | small-object recall |
| A3 | RF-DETR-M/L | full + tiles | `mask_region` + `do_not_mask` | false-mask reduction |
| A4 | RF-DETR-Seg-S/M | if masks needed | pseudo/true masks | precision mask test |

### Inference output

Return JSON:

```json
{
  "image_id": "scratch_batch_002_0687",
  "regions": [
    {
      "label": "mask_region",
      "source_label": "crossed_out",
      "confidence": 0.82,
      "box_xyxy_pixels": [249, 539, 395, 587],
      "box_yxyx_1000": [337, 277, 367, 438],
      "recommendation": "mask_before_ocr"
    }
  ]
}
```

Apply padding by label:

- `scribbled_out`: 2–4 px.
- `crossed_out`: 4–8 px horizontally/vertically.
- `large_cut`: 0–2% page dimension, but cap by valid-answer overlap.

### Strengths

- Directly uses current annotation format.
- One model pass returns coordinates.
- Good production story: no LLM call, no agentic loop, low marginal cost.
- Strongest upside if team labels more boxes.
- Can be exported/deployed locally.

### Risks

- Small marks may be missed unless tiling is used.
- Unlabeled problem regions become false background if you train on partially annotated pages; only include known annotated pages or crop around labeled regions for first run.
- Detector mAP may look good while masking deletes valid answers; must measure valid-answer overlap and OCR delta.
- RF-DETR is newer than YOLO/Detectron2; keep a Mask R-CNN/Detectron2 baseline if training instability appears.

### Expected outcome for current data

With ~1k+ team annotations and ~1k+ canonical maskable boxes locally, expect a meaningful proof-of-concept. I would consider it promising if the tiled detector reaches:

- obvious-case mask-category recall >90–95%,
- false non-mask masking <2%,
- OCR/grading improvement on held-out pages after threshold calibration.

If it cannot beat these targets, either annotations are too noisy/incomplete or the labels are not aligned with the actual OCR failure cases.

---

## 5. Method B — Candidate Proposal + DINOv2 / Small-CNN Crop Classifier

### Summary

Instead of asking one detector to find tiny regions on huge pages, over-generate candidate regions using cheap document-image heuristics, then classify high-resolution crops as `mask`, `do_not_mask`, or `review`.

This is a very different method from Method A. It tests whether a **data-efficient classifier plus high-recall proposals** beats an end-to-end detector on tiny scribbles and crossed-out math.

### Why this can work with limited data

- Transfer learning is the standard way to train vision classifiers with small datasets: initialize from a pretrained model or use it as a fixed feature extractor.
- DINOv2 provides strong general visual features usable with lightweight task-specific modules like linear classifiers, and it is specifically positioned as useful without large labeled datasets.
- Older struck-out handwriting work found strong results with feature/classifier + graph/structure methods; more recent struck-out line segmentation work also uses a hybrid of hand-crafted features and deep models.

### Pipeline

```text
image
  -> grayscale / binarize / normalize
  -> candidate proposal generator
      - connected components
      - Hough / probabilistic line segments
      - ink-density windows
      - diagonal/X/zigzag stroke candidates
      - optional text-line grouping
  -> crop each candidate with context
  -> classifier: mask vs do_not_mask vs review
  -> merge boxes + calibrate threshold
  -> mask accepted `crossed_out` / `scribbled_out` / `large_cut` regions only
```

### Candidate proposal generator

Goal: **recall first**, precision second. The classifier handles precision.

Generate candidate boxes from:

1. **Dense scribble proposals**
   - sliding windows / connected components with high ink density and irregular shapes.
   - catches dense scratch regions.
2. **Long-stroke proposals**
   - Hough lines / skeleton lines for horizontal, diagonal, X, wave-like or zigzag marks.
   - expand line segments into boxes around nearby text components.
3. **Text-line / component proposals**
   - group connected components into line-level boxes.
   - detect abnormal overlap, unusually high stroke count, extra crossing strokes.
4. **Large-cut proposals**
   - low-resolution pass for large diagonal X or page-block cuts.
   - boxes can be much larger than small scribble candidates.

Reject obvious non-candidates before the classifier:

- too small to affect OCR,
- pure printed borders/table lines if known,
- page edges / scanning artifacts,
- components with no ink.

### Classifier options

Start with frozen features first:

1. **DINOv2-small/base frozen embedding + logistic regression / small MLP**
   - Very data-efficient.
   - Fast to iterate.
   - Easy to inspect false positives.
2. **MobileNetV3 / EfficientNet-B0 fine-tune**
   - Better for edge/CPU deployment.
   - May need more augmentation.
3. **ResNet18 baseline**
   - Simple and proven; useful as sanity check.

Input crop sizes:

- 224×224 for first run.
- 384×384 if tiny line detail is lost.
- Include context: crop = candidate box padded 1.5–2.5×, with original candidate box optionally drawn into an extra channel/mask.

### Training examples

Positive examples:

- Every `crossed_out`, `scribbled_out`, and `large_cut` box.
- Augmented variants of each positive.
- Synthetic strikethrough/scribble overlays on clean handwriting for coverage.

Hard negatives:

- `valid_answer` boxes.
- `overwritten`, `unclear`, and any other non-mask category.
- Normal dense math lines.
- Fraction bars, underlines, diagrams, geometric construction lines.
- Teacher marks that should not be hidden.
- Random text-line crops far from positives on manually reviewed clean pages.

Unclear:

- Keep `manual_review` out of training at first.
- Later use it as a reject/uncertain class if there are enough examples.

### Hard-negative mining loop

1. Train first classifier.
2. Run it on held-out pages and unlabeled pages.
3. Collect top false-positive candidates: normal handwriting predicted as `mask`.
4. Label only those false positives.
5. Retrain.

This can improve precision faster than randomly labeling more pages.

### Metrics

Measure the cascade in parts:

1. **Proposal recall:** percent of GT `crossed_out`, `scribbled_out`, and `large_cut` boxes with any candidate IoU > 0.1 or coverage > 80%. Target: >98%. If not, fix proposals before training classifier.
2. **Classifier precision/recall:** on candidate crops.
3. **End-to-end mask safety:** same metrics as Method A.
4. **Runtime:** proposal generation + classifier pass per page.

### Strengths

- Very low inference cost, especially with small CNN.
- More data-efficient than full-page detector.
- Keeps tiny marks high resolution.
- Interpretable: you can see whether failure is proposal miss or classifier confusion.
- Easier to prioritize high precision by thresholding classifier confidence and routing uncertain cases to review.

### Risks

- Proposal generator requires engineering and tuning.
- It may miss unusual large cuts unless large-scale proposals are explicitly included.
- Style drift across tenants/scans can break thresholds.
- More moving parts than Method A.

### Expected outcome for current data

This method should be competitive on small inline cross-outs and scribbles even with limited labels. It may outperform Method A on the median 0.2–0.3% page-area boxes. It may underperform Method A on whole-block `large_cut` unless large-cut proposals are carefully implemented.

---

## 6. Optional Mask Refinement: When Boxes Are Too Coarse

Only add this after Method A/B shows detection is useful.

Options:

1. **Box mask with padding** — cheapest and likely enough if valid-answer overlap is low.
2. **Ink-only mask inside box** — threshold dark pixels inside predicted box, dilate slightly, mask only ink pixels rather than the full rectangle.
3. **SAM2 box-prompted refinement** — use predicted boxes as prompts to produce masks, then intersect with dark-ink pixels. Use offline/local only if runtime is acceptable.
4. **RF-DETR-Seg / Mask R-CNN** — train instance segmentation if you collect masks or generate high-quality pseudo-masks.

For the current data, option 2 is the best cost/benefit refinement.

---

## 7. Cost Notes

### Training cost

- Both methods can be trained on one rented T4/4090/L4/A10-class GPU.
- Method A likely needs a few hours per sweep if tiled; still cheap compared with recurring VLM/agentic inference.
- Method B can train feature classifiers quickly; DINOv2 feature extraction can be cached once.

### Inference cost

- Method A: GPU best; CPU possible with smaller model but slower. Tiled inference increases latency.
- Method B: can be CPU-friendly if using cached-style small CNN; DINOv2 inference is heavier but still local and deterministic.
- Both avoid per-page LLM calls.

### License risk

- RF-DETR open-source package and Apache-designated weights are Apache 2.0 up to detection Large.
- Ultralytics states trained YOLO models fall under AGPL-3.0 by default; commercial/proprietary use may require Enterprise license. This may erase the cost advantage if used in production.

---

## 8. Three-Day Prototype Plan

### Day 0 — Freeze benchmark

- Export all current annotations into a single canonical dataset.
- Group split by `split_group_key`.
- Create test set with at least:
  - all labels represented,
  - multiple tenants,
  - small scribbles,
  - large cuts,
  - valid-answer hard negatives,
  - unclear/review cases.
- Define OCR/grading comparison pages.

### Dev A — Method A detector

1. Build COCO/YOLO dataset export.
2. Train RF-DETR-S full-page baseline.
3. Train RF-DETR-S/M with full + tiled data.
4. Run threshold sweep.
5. Produce JSON predictions and masked images for held-out set.

### Dev B — Method B cascade

1. Implement proposal generator and measure proposal recall.
2. Extract candidate crops and train DINOv2 frozen-feature classifier.
3. Run hard-negative mining once.
4. Produce JSON predictions and masked images for held-out set.

### Shared evaluation

- Region coverage.
- False mask over valid answer.
- Manual-review rate.
- OCR transcript delta.
- Downstream grading delta.
- Runtime per page.

---

## 9. Decision Matrix

| Dimension | Method A: RF-DETR detector | Method B: proposal + classifier |
|---|---:|---:|
| Matches current box labels | Excellent | Good |
| Data efficiency with ~1k images | Medium-good | Good-excellent |
| Tiny scribble handling | Good only with tiling | Excellent if proposals recall high |
| Large cut handling | Good | Medium unless explicitly proposed |
| Implementation speed | Fast | Medium |
| Production simplicity | Excellent | Medium |
| CPU inference | Medium/weak | Good |
| Debuggability | Medium | Excellent |
| Accuracy upside with more labels | High | Medium-high |
| License/commercial fit | Good with RF-DETR Apache sizes | Good if using PyTorch/Meta-compatible stack |

**My bet:** Method A wins overall if tiled training is done correctly and labels are clean. Method B is the best hedge and may win on small inline marks with the current limited data.

---

## 10. Sources Used

### Handwritten strike-out / deletion evidence

- Chaudhuri et al., **“An approach for detecting and cleaning of struck-out handwritten text”**, Pattern Recognition, 2017.  
  https://www.sciencedirect.com/science/article/abs/pii/S003132031630190X  
  Evidence: struck-out text can produce nonsense OCR output; paper frames the same block-before-OCR idea and reports ~91% F-measure on 500 pages for struck-out detection.

- UTS OPUS mirror of the same paper with accessible abstract/results.  
  https://opus.lib.uts.edu.au/handle/10453/125478

- Shivakumara et al., **“Text line segmentation from struck-out handwritten document images”**, Expert Systems with Applications, 2022.  
  https://www.sciencedirect.com/science/article/pii/S0957417422014075  
  Evidence: everyday handwritten documents include writing, erasing, striking out, and overwriting; answer-script evaluation is explicitly named as an application; hybrid hand-crafted + deep-model component classification is a relevant approach.

- Wang, **“Leveraging Structure Knowledge and Deep Models for the Detection of Abnormal Handwritten Text”**, arXiv:2410.11670, 2024.  
  https://arxiv.org/abs/2410.11670  
  Evidence: recent abnormal-handwriting work uses a two-stage structure + deep model approach for deletion/replacement/insertion-style abnormalities.

### Detection / small-object evidence

- RF-DETR GitHub and docs.  
  https://github.com/roboflow/rf-detr  
  https://mintlify.wiki/roboflow/rf-detr/introduction  
  https://mintlify.wiki/roboflow/rf-detr/train/overview  
  Evidence: RF-DETR supports object detection and segmentation, uses a DINOv2 backbone, has Apache-designated models up to detection Large, supports custom fine-tuning in COCO/YOLO format, and reports real-time benchmark numbers.

- Robinson et al., **“RF-DETR: Neural Architecture Search for Real-Time Detection Transformers”**, arXiv:2511.09554 / ICLR 2026.  
  https://arxiv.org/abs/2511.09554  
  Evidence: fine-tunes a pretrained detector on target datasets and searches accuracy-latency Pareto configurations.

- Akyon et al., **“Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection”**, arXiv:2202.06934, 2022.  
  https://arxiv.org/abs/2202.06934  
  Evidence: small objects have too few pixels after resizing; slicing improved AP by 5–7 points in reported experiments, and slicing-assisted fine-tuning improved further.

### Transfer learning / classifier-cascade evidence

- Meta AI, **DINOv2** blog.  
  https://ai.meta.com/blog/dino-v2-computer-vision-self-supervised-learning/  
  Evidence: DINOv2 gives strong visual features usable with lightweight task-specific modules like linear classifiers, useful when annotations are a bottleneck.

- Hugging Face DINOv2 docs.  
  https://huggingface.co/docs/transformers/model_doc/dinov2  
  Evidence: DINOv2 provides all-purpose visual features across distributions/tasks and can be used through standard Transformers APIs.

- PyTorch transfer learning tutorial.  
  https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html  
  Evidence: pretrained networks are standard for small datasets; can fine-tune or use fixed feature extractor.

### Mask refinement / augmentation evidence

- Meta, **SAM2**.  
  https://ai.meta.com/research/sam2/  
  https://arxiv.org/abs/2408.00714  
  Evidence: promptable segmentation in images/videos; image segmentation more accurate/faster than original SAM per paper. Use only as optional local refinement, not first-line method.

- Shonenkov et al., **“Handwritten text generation and strikethrough characters augmentation”**, arXiv:2112.07395, 2021.  
  https://arxiv.org/abs/2112.07395  
  Evidence: synthetic strikethrough/blot augmentation can improve handwriting model robustness.

- Zenodo, **Single-Writer Synthetic Strikethrough Dataset**, 2022.  
  https://zenodo.org/records/6406539  
  Evidence: public synthetic strike-through styles include single/double horizontal, diagonal, cross, wave, zigzag, and scratch.

### License caution

- Ultralytics license page.  
  https://www.ultralytics.com/license  
  Evidence: Ultralytics says trained YOLO models fall under AGPL-3.0 by default and Enterprise is needed to avoid AGPL constraints in proprietary/commercial products.

- Detectron2 GitHub.  
  https://github.com/facebookresearch/detectron2  
  Evidence: Apache-2.0 detection/segmentation framework; useful fallback if RF-DETR training is unstable or if Mask R-CNN baseline is wanted.
