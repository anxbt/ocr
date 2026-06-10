# Experiment Log

Chronological journal of every experiment, decision, and observation made on this project. Append-only. The most recent entry is at the bottom.

Each entry uses the same schema so an AI agent or future-you can scan it consistently:

- **Status** — what state the experiment ended in
- **Hypothesis** — what we expected before running it
- **Setup** — code, hardware, inputs, hyperparameters
- **Results** — concrete numbers
- **Interpretation** — what those numbers actually mean
- **Artifacts** — files / directories produced
- **Cost & wall-clock** — money + time spent
- **Triggered** — what decisions this entry led to

For the *why* behind any concept mentioned here (CER, LoRA, SAM2, Modal, etc.), see [CONCEPTS.md](CONCEPTS.md).

---

## 2026-05-24 — V1 heuristic detector (density-only sliding window)

**Status:** abandoned (failed)
**Hypothesis:** A simple ink-density heuristic over sliding windows can flag crossed-out / scribbled regions on exam pages.
**Setup:**
- Notebook: `notebooks/02_baseline_detector.ipynb`
- Method: adaptive threshold → 40×40 sliding window → flag if window > 40% ink → dilate-merge → bbox
- Dataset: 100 JPGs at `/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images/`

**Results:**
- 26/100 pages flagged with at least one region
- 74/100 pages had ZERO regions flagged — every big-X cross-out was missed
- False positives: horizontal ruled lines, underlines under final answers, college/institution logos
- Asymmetric on diagrams: clean Venn diagram flagged, X'd-out Venn missed

**Interpretation:**
A 2-line X over a 200-px answer is ~5% density — far below the 0.4 threshold. The threshold can't be lowered without flooding false positives. Density alone is the wrong signal for cancellation detection.

**Artifacts:** `outputs/*.png` (3-panel visualisations)
**Cost:** $0
**Triggered:** V2 attempt with additional features (Hough line crossings, top-of-page logo mask).

---

## 2026-05-24 — V2 heuristic detector (density + Hough crossings + AND/OR rules)

**Status:** abandoned (failed at the root, not patchable)
**Hypothesis:** Adding line-crossing detection + page-region masking will fix V1's misses without exploding false positives.
**Setup:**
- Notebook: `notebooks/03_detector_v2.ipynb`
- Method: V1 + horizontal-stroke removal + top-8% header mask + Hough line-crossing count + flag if `(density > 0.4 AND crossings >= 2) OR (crossings >= 4)` + aspect-ratio post-filter for underlines

**Results:**
- 73/100 pages flagged — overshoot from V1's 26
- Still misses big-X cross-outs (`HoughLinesP` minLineLength=60 rejects curved or broken fast pen strokes)
- Grid paper false positives (V2 strips horizontal lines but not vertical — every grid intersection triggers crossings detector)
- Math notation false positives (`6` crossed out with `3` written beside it gets flagged as cancellation — it's a math correction, not scribble)
- Geometry false positives (triangle corner with angle-arc + label looks chaotic)
- Dense handwriting false positives (sequences like "bit D … bit C …" actual answers flagged)
- Over-merging: `MERGE_KERNEL=3` (120-px dilation) joins unrelated regions into one giant bbox

**Interpretation:**
The remaining hard cases (math correction vs scribble, geometry construction vs chaos, dense legitimate handwriting vs dense scribble) all require **semantic judgment** that pixel-level heuristics cannot perform. Continued patching = whack-a-mole. Need to pivot away from hand-coded CV.

**Artifacts:** `outputs_v2/*.png` (5-panel visualisations), `/Users/rishav/.claude/plans/witty-rolling-sonnet.md` (the V2 design plan, now superseded)
**Cost:** $0
**Triggered:** Decision to abandon heuristic CV and switch to a VLM-based approach.

---

## 2026-05-24 — Pivot decision: VLM-as-labeler over heuristic CV

**Status:** committed
**Hypothesis:** A pretrained vision-language model can zero-shot label cancellation regions far better than any hand-coded heuristic, with no training data needed.
**Setup:**
- Considered: Anthropic API (single-vendor), OpenRouter (multi-model gateway)
- User pushback: "Why not OpenRouter so we can test multiple models for ~$1-2 instead of committing to one vendor?"
- Outcome: chose OpenRouter as the API gateway. Future tasks involving VLM/LLM should default to OpenRouter unless there's a specific reason for a single vendor.

**Interpretation:**
This is a strategic decision more than an experiment. It establishes the pattern for all subsequent multi-model work in the project.

**Triggered:** Qwen 2.5-VL-72B chosen as the first labeler candidate.

---

## 2026-05-25 — Qwen v1 labeling: 2-class scheme

**Status:** superseded by v2
**Hypothesis:** A simple 2-class taxonomy (`scribble` vs `final_answer`) is sufficient for the detection task.
**Setup:**
- Script: [scripts/label_with_qwen.py](scripts/label_with_qwen.py)
- Model: `qwen/qwen-2.5-vl-72b-instruct` via OpenRouter
- Classes: `scribble`, `final_answer`
- Output format: YOLO labels at `data/labels/<stem>.txt`, raw JSON at `data/raw_vlm/<stem>.json`

**Results:**
- 100/100 pages labelled successfully
- Cost: ~$0.50 total
- Output schema worked end-to-end

**Interpretation:**
The 2-class scheme is too coarse for the assignment's actual taxonomy. The problem statement specifies 6 cancellation types. v2 needed.

**Artifacts:** `data/labels/` (100 files), `data/raw_vlm/`
**Cost:** ~$0.50
**Triggered:** v2 with 6-class scheme (matching the assignment specification).

---

## 2026-05-25 — Qwen v2 labeling: 6-class scheme

**Status:** done (active labels)
**Hypothesis:** A 6-class taxonomy matching the problem statement gives downstream OCR + grading more semantic information.
**Setup:**
- Script: [scripts/label_with_qwen_v2.py](scripts/label_with_qwen_v2.py)
- Classes: `crossed_out`, `cancelled_work`, `scribbled_out`, `overwritten`, `unclear`, `valid_answer`
- Prompt explicitly exempts math notation (`⇒`, `→`, equals-with-arrow), geometry construction marks, ruled/grid lines, institutional logos, and single-digit edit strokes — the things V2 heuristics had falsely flagged

**Results:**
- 96/100 pages labelled (4 failures: `kk_035`, `kk_076`, `kk_085`, `kk_089` — Qwen returned malformed JSON or provider errors)
- Cost: ~$0.50 total
- Outputs at `data/labels_v2/` (96 files)

**Interpretation:**
6-class labels are the active source of truth for cancellation detection. The 4 missing pages need either a Qwen retry or a switch to Sonnet for just those four.

**Artifacts:** `data/labels_v2/`, `data/raw_vlm_v2/`, `data/classes_v2.txt`
**Cost:** ~$0.50
**Triggered:** Sonnet OCR pipeline (extract_text.py) can now run.

---

## 2026-05-25 — Sonnet OCR pipeline v0 (white-fill masking)

**Status:** superseded — has known bugs (kk_004 hallucination, kk_010 pass-through)
**Hypothesis:** Mask cancelled regions with white-fill, then run Claude Sonnet 4.6 OCR on both raw + masked images; the diff between them proves masking removed cancelled content.
**Setup:**
- Script: [scripts/extract_text.py](scripts/extract_text.py) (pre-Phase-A version)
- Masking: `masked[y1:y2, x1:x2] = (255, 255, 255)` — paint the bbox pure white
- OCR: `anthropic/claude-sonnet-4.6` via OpenRouter, two calls per page (raw + masked)
- Prompt: generic OCR instructions, no bbox context passed to Sonnet
- Inputs: 96 pages from `data/labels_v2/`
- Outputs: `outputs_text/<stem>_{original,cleaned,diff}.txt` + `<stem>_masked.jpg`

**Results:**
- 96/100 pages processed in 1972 s (~33 min)
- Total characters removed by masking: 1,043 across the corpus
- Top removal: kk_024 (208 → 1, 207 chars removed)
- Per-page Sonnet cost: ~$0.015 (two calls × ~$0.0075)
- Total Sonnet cost: ~$1.50

**Interpretation:**
End-to-end pipeline works. User flagged specific failures in [rough.txt](rough.txt):
- **kk_004**: whole image is masked but `_cleaned.txt` still contains values — actually a hallucination, Sonnet invented a diagram description ("diagonal lines drawn on lined notebook paper") to fill the white rectangle
- **kk_010**: cleaned.txt is identical to original.txt — Sonnet just echoed the original OCR without re-reading after masking

Both failures share a root cause: the masking strategy gives Sonnet ambiguous signals.

**Artifacts:** `outputs_text/` (the legacy baseline, preserved for historical comparison)
**Cost:** ~$1.50
**Wall-clock:** 33 min
**Triggered:** Phase A bug-fix sprint (cv2.inpaint, bbox-in-prompt, eval harness, SAM2 wrapper).

---

## 2026-05-25 — Assignment-format output script

**Status:** done
**Hypothesis:** The assignment requires a specific output schema (per-image txt with `image_id`, `has_cancelled_work`, `regions[].label`, `regions[].box`, `recommendation`). Produce it from the existing v2 labels.
**Setup:**
- Script: [scripts/format_assignment_output.py](scripts/format_assignment_output.py)
- Recommendation mapping: `crossed_out` / `cancelled_work` / `scribbled_out` → `ignore_for_grading`; `overwritten` / `unclear` → `manual_review`; `valid_answer` → `keep_as_answer`

**Results:**
- 100/100 pages produce a `outputs_assignment/<stem>.txt` plus a consolidated `report.json` and `summary.txt`

**Artifacts:** `outputs_assignment/`
**Cost:** $0 (pure data transformation from existing labels)
**Triggered:** Assignment deliverable is now producible end-to-end.

---

## 2026-05-25 — YOLO Tier-1 detector training (incomplete)

**Status:** paused — training interrupted at epoch 5/100; also has a path bug
**Hypothesis:** A YOLOv11n trained on the Qwen-labelled bboxes can replace the Qwen API call at inference for free local detection.
**Setup:**
- Scripts: [scripts/prepare_yolo_dataset.py](scripts/prepare_yolo_dataset.py), [scripts/train_tier1.sh](scripts/train_tier1.sh), [scripts/evaluate_tier1.py](scripts/evaluate_tier1.py)
- Source labels: 96 v2 files (6-class)
- Class collapse: 6 classes → 2 (`cancelled` and `valid_answer`); dropped `overwritten` and `unclear` (zero training examples)
- Split: 76 train / 10 val / 10 test, stratified by (has_cancelled, has_valid_answer), seed=42
- Model: `yolo11n.pt` (~5 MB pretrained)
- Hyperparameters: `imgsz=1280`, `batch=8`, `device=mps`, `epochs=100`, `patience=20`

**Results:**
- 4 epochs completed cleanly. Epoch 4 metrics: `mAP50=0.045`, `mAP50-95=0.007`, `train/box_loss=2.53`
- Loss was decreasing (3.0 → 2.5) — model was learning, just hadn't trained long enough
- Training was interrupted partway through epoch 5
- Path bug: `runs/detect/runs/detect/tier1_baseline/` got double-nested because `train_tier1.sh` does `cd "$(dirname "$0")/.."` then passes `project='runs/detect'`. [scripts/evaluate_tier1.py:28](scripts/evaluate_tier1.py#L28) expects the non-nested path so eval can't currently find the weights.

**Artifacts:** `runs/detect/runs/detect/tier1_baseline/{results.csv,weights/}`, `data/yolo/{data.yaml,split.json,images/,labels/}`
**Cost:** $0 (local Mac)
**Triggered:** A future "fix path + resume training to 100 epochs" task. Not on the critical path for the OCR pipeline.

---

## 2026-05-26 — Phase A Step 1: cv2.inpaint replaces white-fill

**Status:** shipped
**Hypothesis:** Replacing the hard white rectangle with `cv2.inpaint` (TELEA fast-marching) will look like blank paper to Sonnet and stop the kk_004-style hallucination.
**Setup:**
- File modified: [scripts/extract_text.py:81-109](scripts/extract_text.py#L81-L109) — `mask_cancelled` function
- Algorithm: build a binary mask of all cancelled bboxes (padded 10 px each side), then `cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)`
- Dependency: numpy added to imports (was implicit before via cv2)

**Results (verification re-run on kk_004 + kk_010 only, ~$0.03 cost):**
- **kk_004**: cleaned.txt went from 142 chars of hallucinated diagram description (`"4\n\n[diagram: two diagonal lines drawn on lined notebook paper..."`) to 1 char (`"4"`, just the page number). The hallucination is **completely gone**.
- **kk_010**: changed but not yet evaluated alone (Step 2 was needed too)

**Interpretation:**
Inpaint is a structural fix. By making the masked region look like continuous paper, Sonnet has no signal that content was hidden — so it doesn't try to "recover" or guess what was there.

**Artifacts:** modified `scripts/extract_text.py`; `/tmp/inpaint_test/kk_{004,010,024,079}_COMPARE.jpg` side-by-side visual comparisons
**Cost:** ~$0.03 (2 Sonnet re-runs)
**Wall-clock:** 15 minutes implementation + 1 minute verification
**Triggered:** Step 2 (bboxes into the prompt) was the next layer of defense.

---

## 2026-05-26 — Phase A Step 2: explicit bbox list passed into Sonnet prompt

**Status:** shipped
**Hypothesis:** Telling Sonnet directly via the prompt "these regions were cancelled, ignore them" gives it a second reinforcing signal beyond the visual inpaint — should fix the kk_010 pass-through.
**Setup:**
- Files modified: [scripts/extract_text.py:46-104](scripts/extract_text.py#L46-L104) — `BASE_OCR_PROMPT` renamed; added `build_ocr_prompt(cancelled_bboxes)` and `extract_cancelled_bboxes(label_path, classes, w, h)` helpers; threaded a `cancelled_bboxes` kwarg through `call_sonnet`
- Call-site: only the masked-image call receives bboxes; the raw-image baseline call gets the unmodified prompt

**Results (verification re-run on kk_004 + kk_010 only):**
- **kk_004**: still 1 char ("4"), same as Step 1 alone — bbox-in-prompt doesn't regress
- **kk_010**: cleaned.txt now **differs** from original.txt — the semantic re-read happened. Pass-through bug fixed. Math notation slightly degraded in this single page (`√3` → `sqrt(3)` and in one place → `13`) — appears to be Sonnet following the "plain-text math" rule in the base prompt more strictly when given more explicit context.

**Interpretation:**
The bbox list gives Sonnet a second, independent signal beyond the visual mask. The minor math regression on kk_010 is a real trade-off — the model is now actively re-transcribing instead of echoing, which slightly affects fidelity on Unicode symbols. Net positive.

**Artifacts:** modified `scripts/extract_text.py`
**Cost:** ~$0.03 (verification re-runs)
**Wall-clock:** 15 minutes
**Triggered:** noted the kk_010 math regression in todos to investigate after Step 4 (SAM2 might fix it via better masks).

---

## 2026-05-26 — Phase A Step 3: image preprocessing library (built, not plumbed)

**Status:** built; not yet integrated into the active pipeline
**Hypothesis:** Phone-scanned exam pages will have rotation, perspective skew, uneven illumination. A standard preprocessing pipeline (deskew + illumination normalisation + contrast + optional upscale) will benefit downstream OCR — *particularly* future small student models.
**Setup:**
- New file: [scripts/preprocess_page.py](scripts/preprocess_page.py)
- Functions: `deskew()` (projection-profile rotation search), `normalize_illumination()` (morphological background subtraction), `enhance_contrast()` (CLAHE on L-channel), `maybe_upscale()` (cubic interpolation if width < 1600)
- Library AND CLI — importable from training scripts later
- Smoke-tested on kk_004 / kk_010 / kk_024 / kk_079 / kk_001

**Results:**
- All four operations work end-to-end
- Comparison strips at `/tmp/preprocess_test/*_COMPARE.jpg`
- NOT plumbed into [scripts/extract_text.py](scripts/extract_text.py) because deskew rotates and upscale resizes — both would invalidate the existing Qwen v2 bboxes (which are in raw-image pixel coords)

**Interpretation:**
Useful infrastructure for Phase B (training a smaller student model that's less robust to noise than Sonnet). To use in the active pipeline, we'd need to either re-run Qwen labelling on preprocessed images (~$0.50) or restrict to dimension-preserving steps only (illumination + contrast).

**Artifacts:** `scripts/preprocess_page.py`, `/tmp/preprocess_test/`
**Cost:** $0
**Wall-clock:** 2.5 hours
**Triggered:** Plumbing decision deferred to Phase B.

---

## 2026-05-26 — Phase A Step 4: SAM2 pixel-precise masking (opt-in)

**Status:** built; opt-in via env var; not the default
**Hypothesis:** SAM2 returning a per-pixel ink mask (instead of a rectangle) will solve `kk_004`-style "bbox doesn't fully cover the ink" cases without bleeding into adjacent valid text.
**Setup:**
- New file: [src/preprocessing/sam_mask.py](src/preprocessing/sam_mask.py) — wraps `transformers.Sam2Processor` + `Sam2Model` (note: uses `transformers` rather than the standalone `sam2` package, because standalone `sam2` has a CUDA-Triton dependency that breaks Apple Silicon MPS)
- Model: `facebook/sam2-hiera-base-plus` (~150 MB)
- Integration: `mask_cancelled(strategy='sam2')` env var: `MASK_STRATEGY=sam2 python scripts/extract_text.py`. Default remains `rect`.
- Latency: ~1 sec/box on Mac M4 MPS

**Results — A/B test on 5 representative pages:**

| Page | RECT inpaint | SAM2 inpaint | Winner |
|---|---|---|---|
| kk_004 | "4" (1 char, correct) | "4" (1 char, correct) | tied |
| kk_010 | math notation degraded (`sqrt(3)`, `184`, `13`) | math notation preserved (`√3/2`, `20/√3 + 60/√3`) | **SAM2** |
| kk_024 | "(blank page - all content cancelled)" | "The entire content of this page falls within the cancelled region..." | tied (both correct, just different phrasing) |
| kk_052 | 473 chars of math content preserved | "(no gradable content)" 21 chars — **over-masked the valid math** | **RECT** |
| kk_079 | 637 chars | 622 chars | practically tied |

**Interpretation:**
SAM2's pixel-precision is a double-edged sword. When the Qwen bbox cleanly contains only cancelled ink → SAM2 wins (kk_010). When the Qwen bbox covers too much (incl. valid content) → SAM2's precision faithfully masks the valid content too (kk_052). Pixel-precise masking only helps if the upstream bboxes are also precise.

Kept rect as default. SAM2 stays as an experimental option.

**Artifacts:** `src/preprocessing/sam_mask.py`, `outputs_text_v1_sam2_subset/` (5 pages)
**Cost:** $0 (local Mac MPS)
**Wall-clock:** ~1 day implementation + experiment
**Triggered:** Decision to keep rect as default; SAM2 production deploy gated on tighter upstream bboxes (Phase B fine-tuned detector).

---

## 2026-05-26 — Phase A Step 5: eval harness (CER/WER)

**Status:** shipped — load-bearing infrastructure
**Hypothesis:** We can't reason about pipeline quality without numbers. Character Error Rate is the OCR-industry standard.
**Setup:**
- New file: [tests/eval_harness.py](tests/eval_harness.py)
- Library: `jiwer` for CER + WER computation
- Schema: `python tests/eval_harness.py --reference DIR1 --candidate DIR2` — compares `*_cleaned.txt` files between two directories, produces per-page CER/WER + aggregate stats + sentinel-page callouts (kk_004, kk_010)
- Self-test mode: identity check (reference == candidate must return CER=0)

**Results:**
- Self-test passes (CER=0 across 96 identity pairs)
- Manually-degraded test correctly flags regressions

**Interpretation:**
From this point on, no pipeline change ships without a CER number against the golden set. The harness is the regression test suite.

**Artifacts:** `tests/eval_harness.py`
**Cost:** $0
**Wall-clock:** 1 hour
**Triggered:** Re-baselining the golden set on the full 96 pages, now that we have a way to measure it.

---

## 2026-05-26 — Phase A re-baseline: outputs_text_v1_golden produced

**Status:** done — `outputs_text_v1_golden/` is now the project's reference set
**Hypothesis:** With Step 1 (cv2.inpaint) and Step 2 (bbox-in-prompt) shipped, re-running the full 96-page pipeline produces a cleaner golden than the original `outputs_text/`.
**Setup:**
- Same script as v0 ([scripts/extract_text.py](scripts/extract_text.py)) but with Phase A code changes
- Output directory: `outputs_text_v1_golden/` (env var `OUT_DIR` override)
- Default masking strategy: `rect` (SAM2 stays opt-in)
- Inputs: all 96 v2-labelled pages

**Results:**
- 96/96 pages re-OCR'd cleanly
- Wall-clock: 2457 s (~41 min)
- Total chars removed by masking: 1,155 (vs original v0's 1,043) — **+11%**
- Top removal: kk_024 (240 → 36, 204 chars removed)
- kk_004 hallucination resolved: cleaned.txt now "4" instead of invented diagram description
- kk_010 pass-through resolved: cleaned.txt now differs from original.txt

**Interpretation:**
`outputs_text_v1_golden/` is the new reference. Every downstream comparison (Chandra B1, fine-tuned Chandra B3, etc.) is scored against this directory.

CER comparison v0 vs v1_golden via eval_harness: mean CER 60.41%, median 9.02%, 52/96 pages with CER > 8%. **High CER here doesn't mean v1 is worse — it means v1 differs a lot from a known-buggy v0** (the v0 had hallucinations on the very pages that improved most).

**Artifacts:** `outputs_text_v1_golden/` (96 pages × 4 files), `outputs_text_v1_golden/summary.txt`, `outputs_text_v1_golden/eval_report.tsv`
**Cost:** ~$1.50 (96 pages × 2 Sonnet calls)
**Wall-clock:** 41 min
**Triggered:** Phase B planning — Chandra OCR 2 distillation experiment.

---

## 2026-05-26 — CONCEPTS.md created

**Status:** done — living document, append-only
**Hypothesis:** Engineering decisions need a central reference so future-us / employer / AI agents can defend them.
**Setup:**
- New file: [CONCEPTS.md](CONCEPTS.md) at the project root
- 12 sections: problem context, pipeline architecture, detection / masking / OCR concepts, Chandra OCR 2 context, distillation + LoRA, evaluation, engineering choices, defensible Q&A, current artifacts, open questions, change log

**Triggered:** Documentation conventions for the rest of the project.

---

## 2026-05-26 → 2026-05-27 — Phase B1: Chandra OCR 2 off-the-shelf baseline

**Status:** completed (partial — 57/96 pages; 39 failed with MPS OOM near the tail)
**Hypothesis:** Chandra OCR 2 (open-source, purpose-built for OCR, claimed 85.9% on olmocr-bench) should produce CER reasonably close to Sonnet 4.6 on our masked exam pages.
**Setup:**
- New file: [scripts/chandra_baseline.py](scripts/chandra_baseline.py)
- Model: `datalab-to/chandra-ocr-2` (7B params, Qwen3.5 architecture, `Qwen3_5ForConditionalGeneration`)
- Loaded via `transformers` + `chandra-ocr[hf]` wrapper
- Hardware: Mac M4, MPS backend, bf16 precision
- Prompt type: `"ocr"` (simpler than `"ocr_layout"` — just "OCR this image to HTML")
- Inputs: `outputs_text_v1_golden/*_masked.jpg` (96 inpainted pages)
- Outputs: `outputs_text_chandra_baseline/<stem>_cleaned.txt` after `parse_markdown(result.raw)` post-processing

**Results:**
- 57/96 pages succeeded; 39 failed with MPS out-of-memory at the tail (around page 95+)
- Wall-clock: 57,958 s = **16 hours** (vs ~50 min optimistic estimate)
- Per-page latency: median 237 s, p90 570 s, **max 21,793 s = 6 hours on a single page (kk_002 — Chandra entered an autoregressive runaway and generated 15,442 chars)**
- **Mean CER vs Sonnet golden: 2,292%** (yes, two-thousand-percent)
- Median CER: 123%
- p95 CER: 498%
- Pages with CER > 8%: 57 / 57
- Worst sentinel: kk_004 — Sonnet outputs `"4"` (1 char), Chandra outputs 1,189 chars of fabricated graph descriptions; CER ratio 1188

**Interpretation:**
Hypothesis was wrong, in a useful way. Chandra's strong prior toward dense layout-aware HTML output (image descriptions, alt-text, structured blocks) dominates on our pages. When it sees the smooth inpainted region, it confabulates "a person's finger pointing at a graph" — exactly the failure pattern Sonnet exhibited on kk_004 *before* we switched to inpaint.

The gap is huge enough that there's enormous headroom for fine-tuning to close. Headline conclusion: **off-the-shelf Chandra is not a drop-in for Sonnet on our pipeline**. Fine-tuning is required, OR a different open-source candidate.

Two new failure modes worth fixing in the script before any future run:
- **Runaway generation** — need `max_new_tokens` cap (e.g., 800) to bound generation
- **MPS OOM at the tail** — likely KV-cache buildup over the long run; restart process every ~50 pages would help

**Artifacts:** `outputs_text_chandra_baseline/` (57 files + eval_report.tsv), `/tmp/chandra_b1.log` (full run log), `~/.cache/huggingface/hub/models--datalab-to--chandra-ocr-2` (9.9 GB cached model)
**Cost:** $0 (local Mac)
**Wall-clock:** 16 hours
**Triggered:** New experiment design — scale to ≥1000 training pairs for the fine-tune (B2), use cloud GPU instead of Mac MPS for speed, cap output length.

---

## 2026-05-27 — Employer feedback + new dataset arrival

**Status:** received; pending action
**Context:** Employer (Rohan Prakash, OCR startup) reviewed the in-progress Phase B plan and pushed back:
- "100 might be too low for LoRA. We might need a decent number of papers."
- "While [Chandra] is actually very good — it may not always be bang on in the use case of identifying deletions. I think there is merit in doing a frozen weight tuning certainly."
- "Let me know what size of data might be required and the proper annotations of the dataset as well."

**New dataset provided:** `scratch_dataset_batch_001_improved/`
- 1000 candidate rows, 1492 image files
- Two image categories: `answer_crops/` (855 files) and `full_pages/` (637 files)
- Bucket distribution: 363 ambiguous_review / 250 hard_negative / 200 hard_positive / 145 obvious_positive / 42 full_page_context
- Submission grouping keys present (`curation.split_group_key`) to prevent train-test leakage
- **Pre-existing OCR transcripts from Gemini 3 Flash Preview (1151 files) + Gemini 3 Pro Preview (121 files)** — model provenance stamped in every transcript's `meta.final_model` field
- Schema includes 7-class annotation taxonomy: `crossed_out / scribbled_out / overwritten / valid_math_cancellation / rough_work / unclear / valid_answer` plus `decision` (ignore_for_grading / keep_for_grading / manual_review) and `confidence` (high / medium / low)
- **Critical caveat from the README**: "This is a candidate labeling dataset, not a gold dataset. Sampling buckets are retrieval reasons, not final labels." Their own DATASET_AUDIT.md recommends creating a 300-500 item double-reviewed gold subset.

**Interpretation:**
The pre-existing Gemini transcripts contain line-level bboxes + text but NO cancellation classifications. For our LoRA fine-tune we need:
1. Cancellation labels → re-run Qwen v2 on the 1000 images (~$0.50)
2. Target OCR text (for the distillation labels) → run Sonnet on the masked versions for consistency with v1_golden (~$15)

**Cost estimates for the expanded experiment:**
- Sonnet relabeling 1000 pages: ~$15
- LoRA fine-tune on Modal L4 (~3 hours): ~$2.40
- Held-out eval: ~$0.05
- Buffer for re-runs: ~$10
- **Total: ~$25-30**

**Triggered:**
- Plan revision: scale Phase B from 96 pairs to ~1000 pairs
- Need to request Modal credits from employer (~$25-50 with safety cap)
- Spot-check Gemini transcript quality before committing the Sonnet relabel budget
- Decision on whether to use cloud GPU vs continue on Mac M4 (cloud GPU strongly preferred given Mac's 16-hour run time + MPS OOM on the smaller 96-page job)

---

## 2026-05-27 — Documentation system established (this file + README.md)

**Status:** done
**Hypothesis:** A 3-file markdown system (README + CONCEPTS + EXPERIMENT_LOG) is the right shape for long-term project memory at this scale.
**Setup:**
- [README.md](README.md) — project entry point, index of all docs, current state at a glance
- [CONCEPTS.md](CONCEPTS.md) — already existed; concept glossary + decision rationale, append-only
- [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) — this file; chronological journal of every experiment with consistent schema
- [handoff.md](handoff.md) — kept as-is for short-form "current state, next step" (overwritten often)

**Interpretation:**
Going forward, every experiment gets an entry in this log when complete. Every new concept gets an entry in CONCEPTS.md. handoff.md is the in-progress state, this is the cumulative record.

**Triggered:** Future entries will be appended below this line as Phase B2 (LoRA fine-tune) and beyond run.

---

<!-- Next entry goes below this line. Use the same schema as above. -->

## 2026-06-10 — Zero-shot VLM smoke test on golden val labels (Qwen3-VL-8B vs Qwen2.5-VL-72B)

**Status:** complete
**Hypothesis:** An off-the-shelf small VLM can produce semantically-correct cancellation boxes (especially large_cut full-block extent) without fine-tuning; the 72B teacher should beat the 8B student, and the gap measures distillation headroom.
**Setup:**
- Script: `scripts/smoke_test_vlm.py` (new; cached/idempotent; OpenRouter)
- Sample: 20 val pages from `data/yolo_manual` (12 with large_cut + 8 others, seed 42). Frozen test untouched.
- Images downscaled to max 1280px. temperature 0, max_tokens 2000 (added after the 8B hit a degenerate repetition loop on img_0243: 33k output tokens, boxes marching to y=40,000).
- Metrics: class-aware recall/precision @IoU0.3, GT-area coverage by predicted mask union (extent), valid_answer area wrongly covered (safety).

**Results:** (full tables in `outputs_smoke_vlm/*/report.md`)
- Qwen3-VL-8B: recall@0.3 = 0.00 on every class. 121 crossed_out predictions vs 10 GT (false-positive flood). Class-agnostic mask recall 0.22. Valid-answer area wrongly masked: mean 18%, max 100%.
- Qwen2.5-VL-72B: **large_cut recall 0.54, precision 0.78, mean GT coverage 0.46** — zero-shot, on exactly the semantic-extent class RF-DETR struggles with. But scribbled_out recall 0.02 (tiny marks at 1280px), valid_answer precision 0.01 (sprays 98 predictions), class-agnostic mask recall 0.15. Valid-answer wrongly masked: mean 5%, max 100%.
- Cost: ~$0.04 total for both runs (~$0.0002/page 8B, ~$0.0006/page 72B).

**Interpretation:**
1. Zero-shot small-VLM box drawing is unusable (0.00 recall + hallucination loops) — confirms the design rule "geometry proposes, semantics disposes": small models should judge proposed extents, not draw boxes.
2. The 72B *does* understand large-cut semantic extent zero-shot (0.54/0.78) — validates VLM-as-teacher distillation for exactly the class that needs semantics. Teacher-vs-student gap = real distillation headroom.
3. VLMs are blind to small scribbles at page scale; RF-DETR already owns that class. Confirms the two-tier division of labor (detector for small marks, semantic tier for extents).
4. Both models sometimes fully cover a valid answer (max 100%) — zero-shot VLM output must never auto-mask; abstain/route policy remains mandatory.
5. Caveats: n=20 (13 large_cut boxes), single prompt, no prompt iteration, 1280px downscale handicaps small marks.

**Artifacts:** `scripts/smoke_test_vlm.py`, `outputs_smoke_vlm/qwen3-vl-8b-instruct/{report.md,raw/}`, `outputs_smoke_vlm/qwen2.5-vl-72b-instruct/{report.md,raw/}`
**Cost & wall-clock:** ~$0.04, ~25 min (incl. one 8-min runaway before max_tokens guard)
**Triggered:** Next: (a) crop-level multiple-choice extent task (candidate extents proposed from GT/detector boxes; VLM picks A/B/C) to test the judgment formulation 8B-vs-72B; (b) if the gap holds, teacher-label large_cut extents on the unlabeled pool with 72B for QLoRA distillation into a small model.
