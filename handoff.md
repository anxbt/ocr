# Handoff — Exam OCR Pipeline / Scribble Detector

**Date:** 2026-05-24
**Working dir:** `/Users/rishav/Desktop/exam-ocr-pipeline/`
**Conda env:** `examocr` (Python 3.10, all deps installed)
**Sample dataset:** `/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images/` (100 JPGs)

---

## 1. Goal

Build a pipeline that takes photos of handwritten exam answer sheets and:

1. **Detects and removes scribbles / cross-outs** ← *current focus*
2. Runs Tesseract OCR on the cleaned text
3. Semantically matches transcribed answers against a teacher's answer-key PDF using sentence-transformer embeddings
4. Exposes the pipeline as a FastAPI service (with Celery + Redis for async processing)

Everything downstream of scribble detection is stubbed in `src/`. **The scribble detector is the gating problem** — without reliable detection of what to remove, the rest of the pipeline has nothing to operate on.

---

## 2. Current state

- **V1 baseline** (`notebooks/02_baseline_detector.ipynb`) — sliding-window ink-density detector (40×40 windows, threshold 0.4). Ran on all 100 images. Outputs at `outputs/`. Result: **26/100 flagged**, 74 missed.
- **V2 detector** (`notebooks/03_detector_v2.ipynb`) — V1 + horizontal-line strip + top-8% header mask + Hough line-crossing feature + AND/OR combination logic + aspect-ratio underline filter. Ran on all 100 images. Outputs at `outputs_v2/`. Result: **73/100 flagged**, but user inspection shows many of those are false positives on legitimate content (see § 4).
- **Plan file** at `/Users/rishav/.claude/plans/witty-rolling-sonnet.md` — V2 design plan, now superseded by the pivot decision.
- **Decision pending:** pivot from heuristic CV to a VLM-based detector. Awaiting user to fund OpenRouter ($2) so we can A/B-test 3–4 VLMs on the same 8 representative images.

Production stubs exist (`src/preprocessing/scribble_removal.py`, `src/ocr/transcribe.py`, `src/matching/semantic_match.py`, `src/api/main.py`) but are not the focus until the detector is reliable.

---

## 3. Files in flight

| Path | Status | Notes |
|---|---|---|
| `notebooks/03_detector_v2.ipynb` | **created this session** | 18 cells; built via `/tmp/build_v2_notebook.py` and executed headlessly. Don't edit cells by hand — re-run the builder if structural changes are needed. |
| `outputs_v2/*.png` | **created this session** | 100 five-panel PNGs (`*_detected_v2.png`): original / cleaned binary / density-only flags / crossings-only flags / final boxes. |
| `/tmp/build_v2_notebook.py` | created this session | One-shot nbformat builder for the V2 notebook. Ephemeral; not under version control. |
| `/Users/rishav/.claude/plans/witty-rolling-sonnet.md` | created this session | V2 design plan. Superseded by pivot but kept for reference. |
| `notebooks/02_baseline_detector.ipynb` | unchanged (V1, prior session) | Kept intact for A/B comparison. |
| `outputs/*.png` | unchanged (V1, prior session) | 100 three-panel PNGs. Side-by-side comparison reference. |
| `.env` / `.env.example` | unchanged | Will need `OPENROUTER_API_KEY=...` added once user funds account. |

---

## 4. Failed attempts

### V1 — density-only detector

- **Approach:** adaptive threshold → 40×40 sliding window → flag if window > 40 % ink → dilate-merge → bbox.
- **Why it failed:**
  - Missed **every big-X cross-out** (a 2-line X over a 200-px answer is ~5 % density — far below 0.4).
  - Flagged horizontal **ruled lines** (multiple lines in a window push density past 0.4).
  - Flagged **underlines** under final answers.
  - Flagged **college/institution logos** in the top-right corner.
  - Asymmetric on Venn diagrams: clean Venn + labels **flagged**, X'd-out Venn **missed**.

### V2 — density + Hough crossings + morphology + AND/OR

- **Approach:** added (a) horizontal-stroke removal in preprocess, (b) top-8 % header mask, (c) Hough line-crossing count per window, (d) flag if `(density > 0.4 AND crossings >= 2) OR (crossings >= 4)`, (e) aspect-ratio post-filter for surviving underlines.
- **Symptoms observed in `outputs_v2/` (user-reported):**
  - **Still misses large big-X cross-outs.** `HoughLinesP` `minLineLength=60` rejects curved or broken fast pen strokes.
  - **Grid paper false positives.** V2 strips horizontal lines but **not vertical** — every grid intersection triggers the crossings detector.
  - **Math notation false positives.** `6` crossed out with `3` written beside it (a legitimate edit) gets flagged. `⇒` (equals + arrow + curve) gets flagged.
  - **Geometry false positives.** Triangle corner with angle-arc + label gets flagged because the small dense region looks chaotic.
  - **Dense handwriting false positives.** Sequences like `"bit D … bit C …"` (actual answers) get flagged as scribbles.
  - **Over-merging.** `MERGE_KERNEL=3` (120-px dilation) joins unrelated regions into one giant bounding box; a single-line crossout pulls neighbouring content into the same box.
  - Detection-rate overshoot: 26/100 (V1) → 73/100 (V2), heavy on false positives.
- **Why it failed at the root:** the remaining hard cases (math correction vs scribble, geometry construction vs chaos, dense legitimate handwriting vs dense scribble) all require **semantic judgment** that pixel-level heuristics cannot perform. Continued patching would be whack-a-mole.

---

## 5. Next step

**Run 8 representative images through 3–4 VLMs via OpenRouter and compare side-by-side with V2.**

### Concrete steps

1. **User action:** fund $2 on https://openrouter.ai/ and add `OPENROUTER_API_KEY=...` to `/Users/rishav/Desktop/exam-ocr-pipeline/.env`.
2. **Pick 8 images** covering the failure modes: 1 clean baseline, 1 big-X miss, 1 grid paper, 1 math correction (`6` → `3`), 1 geometry corner with angle arc, 1 dense handwriting that V2 false-flagged, 1 underline, 1 with institutional logo.
3. **Write a small script** (~30 lines) that POSTs each image + a strict prompt (*"return JSON bboxes for scribbled-out / crossed-out regions only; exclude underlines, math symbols like ⇒, geometric construction marks, ruled or grid lines, institutional logos"*) to each of:
   - `anthropic/claude-sonnet-4.6` — strongest reasoning
   - `qwen/qwen-2.5-vl-72b-instruct` — best open-source VLM
   - `meta-llama/llama-3.2-90b-vision-instruct` — Meta's flagship open VLM
   - `google/gemini-2.0-flash-001` — cheap and fast
4. **Render returned bboxes** onto the originals and save under `outputs_vlm_<model>/*.png`.
5. **Eyeball all five folders** (V1, V2, and the per-model VLM outputs) and decide:
   - **VLM clean** → V3 = pure VLM detector pipeline (~$0.02–0.10 / image production cost).
   - **VLM partial** → hybrid: V2 finds cheap candidates → VLM verifies each one.
   - **VLM no better** → V2.1 patches only (vertical-line strip, `MERGE_KERNEL=1`, higher `MIN_CROSSINGS_X`) and accept semantic limits.

**Estimated cost:** ~$0.25 total for the 4-model run.
**Estimated runtime:** ~5 minutes wall-clock.

### Optional 5th comparison point

Also run **Grounding DINO** locally on the same 8 images (free; ~10 min setup via `pip install groundingdino-py` + model download). It's purpose-built for "find regions matching this text prompt" so bbox quality is reliable — a useful free counterpoint to the VLMs.
