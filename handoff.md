# Handoff — Exam OCR Pipeline / Crossed-Out Detection

**Last refreshed:** 2026-05-25 (post terminal-history-loss recovery)
**Working dir:** `/Users/rishav/Desktop/exam-ocr-pipeline/`
**Conda env:** `examocr` (Python 3.10, OpenCV + Ultralytics + requests installed)
**Sample dataset:** `/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images/` (100 JPGs)
**Origin session:** `e2144eb7`

---

## 1. Goal (from `Handwriting_Scratch_Problem_Statement.md`)

Given a handwritten exam page, identify regions containing crossed-out / cancelled / scribbled / overwritten work so that an OCR-based grading pipeline can ignore them. Output the regions in the assignment's specified schema (image_id, has_cancelled_work, regions[], per-region recommendation).

---

## 2. Working pipeline — the Sonnet OCR path

This is the **main deliverable**. It runs end-to-end and the user has confirmed it is "quite accurate."

```
        100 JPG exam pages
                │
                ▼
    [scripts/label_with_qwen_v2.py]
    Qwen 2.5-VL-72B (OpenRouter)
    6-class bbox labels
                │
                ▼
       data/labels_v2/*.txt   (96 of 100 succeed)
                │
                ├──────────────────────────────────┐
                │                                  │
                ▼                                  ▼
   [scripts/extract_text.py]            [scripts/format_assignment_output.py]
   mask cancelled regions               denormalise bboxes
   → Claude Sonnet 4.6 (OpenRouter)     → assignment schema
   OCR both original + masked
                │                                  │
                ▼                                  ▼
       outputs_text/                       outputs_assignment/
       <stem>_original.txt                 <stem>.txt
       <stem>_cleaned.txt                  report.json
       <stem>_diff.txt                     summary.txt
       <stem>_masked.jpg
       summary.txt
```

### Headline results (from [outputs_text/summary.txt](outputs_text/summary.txt))

- **96 of 100** images processed end-to-end (4 labelling-failed images get a `_status_labeling_failed.txt` stub).
- **1972 s** wall-clock (~33 min) for the Sonnet OCR pass.
- **1,043 characters** removed by masking across the whole corpus.
- Top removal: `kk_024.jpg` (208 → 1 chars), `kk_079.jpg` (657 → 409), `kk_052.jpg` (241 → 105).

### Known failures (from [rough.txt](rough.txt))

- `kk_004`: image is fully masked but `cleaned.txt` still contains some values → mask boxes do not fully cover the underlying text.
- `kk_010`: Sonnet passed OCR through unchanged for the cleaned pass — no semantic re-reading.
- Positive notes the user flagged: logos handled well, diagrams tagged accurately. Don't regress these.

---

## 3. Secondary track — YOLO Tier 1 (fast local inference)

Goal: replace the Qwen API call at inference time with a tiny on-device YOLO so the per-page cost drops to zero. **Not on the critical path for the assignment writeup.**

Status: **paused mid-training**. [scripts/train_tier1.sh](scripts/train_tier1.sh) was run once, training process was interrupted at epoch 5/100, and no training process is running now (`/tmp/yolo_train.log` is frozen at 21:43; `ps aux` confirms nothing yolo-related is alive).

Files:
- [scripts/prepare_yolo_dataset.py](scripts/prepare_yolo_dataset.py) — collapses 6 classes → 2 (`cancelled`, `valid_answer`), stratified 76/10/10 split, seed 42. **Done — dataset exists at `data/yolo/`**.
- [scripts/train_tier1.sh](scripts/train_tier1.sh) — YOLOv11n, `imgsz=1280`, `batch=8`, `device=mps`, 100 epochs. **Ran 4 full epochs + part of epoch 5 before stopping.** Reached `mAP@0.5=0.045` (loss still dropping — too early to draw conclusions).
- [scripts/evaluate_tier1.py](scripts/evaluate_tier1.py) — eval + report writer. **Has a path bug:** expects weights at `runs/detect/tier1_baseline/weights/best.pt`, but training actually wrote them to `runs/detect/runs/detect/tier1_baseline/weights/best.pt` (double-nested). See §5 issue (1).

Pass criteria (from the eval script): `mAP@0.5 > 0.30`, `valid_answer P > 0.50`, median CPU inference `< 200 ms`.

---

## 4. Files in the repo

| Path | Purpose |
|---|---|
| `Handwriting_Scratch_Problem_Statement.md` | The assignment brief. |
| `.env` | `OPENROUTER_API_KEY` — already set. |
| `scripts/label_with_qwen.py` | v1 prompt, 2 classes. Superseded — kept for reference. |
| `scripts/label_with_qwen_v2.py` | **v2 prompt, 6 classes. Active.** |
| `scripts/render_labels.py`, `render_labels_v2.py` | Paint Qwen bboxes onto originals for visual review. Output to `outputs_labels*/`. |
| `scripts/extract_text.py` | **Main pipeline: mask + Sonnet OCR.** |
| `scripts/format_assignment_output.py` | **Produces the assignment's required output schema.** |
| `scripts/prepare_yolo_dataset.py` | Secondary track. |
| `scripts/train_tier1.sh` | Secondary track — paused. |
| `scripts/evaluate_tier1.py` | Secondary track — has path bug. |
| `data/labels/` | v1 labels (100 files). Reference only. |
| `data/labels_v2/` | **v2 labels (96 files). Active.** |
| `data/raw_vlm/`, `data/raw_vlm_v2/` | Raw Qwen responses (debug / re-parse). |
| `data/yolo/` | YOLO-formatted dataset for tier 1. |
| `outputs/`, `outputs_v2/` | V1 / V2 heuristic detector visualisations (abandoned approach). |
| `outputs_labels/`, `outputs_labels_v2/` | Qwen bbox visualisations. |
| `outputs_text/` | **Sonnet OCR outputs (389 files = 96 × 4 + summary + 4 status stubs).** |
| `outputs_assignment/` | **Final assignment-format output (100 .txt + report.json + summary.txt).** |
| `runs/detect/runs/detect/tier1_baseline/` | YOLO training run (incomplete). Note the double-nested path. |
| `yolo11n.pt` | Pretrained YOLO weights. Should be `.gitignore`d. |
| `rough.txt` | **User's running notes on what's broken — treat as the issue tracker.** |
| `notebooks/02_baseline_detector.ipynb`, `03_detector_v2.ipynb` | Heuristic V1/V2 experiments, kept for reference. |
| `src/{preprocessing,ocr,matching,api}/` | Production stubs, not the focus until detection is stable. |

---

## 5. Known issues / gotchas

1. **YOLO training output is double-nested.** `runs/detect/runs/detect/tier1_baseline/` because [scripts/train_tier1.sh](scripts/train_tier1.sh) does `cd "$(dirname "$0")/.."` and then passes `project='runs/detect'`. [scripts/evaluate_tier1.py:28](scripts/evaluate_tier1.py#L28) points at the wrong (non-nested) path. Fix before evaluating.
2. **YOLO training is incomplete** (4 epochs out of 100). Resume with `resume=True` from `last.pt`, or restart fresh. **Only relevant if you want to push the secondary track forward.**
3. **`labels_v2/` is missing 4 files.** Those 4 Qwen calls failed; the 4 images get a `*_status_labeling_failed.txt` stub in `outputs_text/`. To close the gap, re-run [scripts/label_with_qwen_v2.py](scripts/label_with_qwen_v2.py) (it skips already-labeled files), or call a stronger model on just those 4.
4. **Mask coverage in `extract_text.py`.** Bboxes from Qwen don't always fully cover the text underneath (kk_004 is the canonical example). Possible fixes: expand each bbox by N pixels before masking, or use a fill colour-matched to surrounding paper instead of pure white.
5. **`yolo11n.pt` + `data/yolo/` + `runs/` are untracked but huge.** Add to `.gitignore` before committing.

---

## 6. Next step — pick up here

Likely priorities (in order):

1. **Decide the assignment writeup format.** [outputs_assignment/](outputs_assignment/) already produces the required per-image text + a `report.json`. May need a top-level `report.md` summarising approach + results + the `rough.txt` failure cases.
2. **Fix the 4 labeling failures** by re-running [scripts/label_with_qwen_v2.py](scripts/label_with_qwen_v2.py) (idempotent — skips existing labels).
3. **Patch `kk_004`-style mask incompleteness:** add a bbox-expansion parameter (e.g. 8 px padding) in [scripts/extract_text.py:81-96](scripts/extract_text.py#L81-L96), re-run on the affected images only, eyeball.
4. **(Optional)** finish YOLO training. Fix the path bug in [scripts/evaluate_tier1.py:28](scripts/evaluate_tier1.py#L28), resume with `resume=True`, then run eval to get a Tier 1 PASS/FAIL.
5. **(Optional)** add a Grounding DINO baseline run on a subset for comparison — gives a "what if we used a purpose-built grounding model" data point in the writeup.

---

## 7. Pointers

- **OpenRouter key:** in [.env](.env). Loaded by both `label_with_qwen*.py` and `extract_text.py` via a small inline `load_env`.
- **Default VLM gateway:** OpenRouter (per project memory — multi-model gateway preferred over single-vendor for experiments).
- **Conda env activation:** `conda activate examocr` then `python scripts/<name>.py` from the project root. `train_tier1.sh` uses an absolute path to the env's python so it doesn't need activation.
- **Memory:** project memory now lives at `~/.claude/projects/-Users-rishav-Desktop-exam-ocr-pipeline/memory/` (migrated this session from the old `-ocr/` path).
