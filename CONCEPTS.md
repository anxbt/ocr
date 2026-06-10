# Exam OCR Pipeline — Concepts & Engineering Decisions

**Living document.** Updated as new decisions are made. Each section explains WHAT a concept is, WHY we used (or didn't use) it, and HOW to defend the choice to a technical reviewer.

**Last updated:** 2026-05-27

---

## 1. The product problem

Student exam answer sheets are messy. Students cross out wrong attempts (cancelled work), scribble over mistakes, write final answers in margins, draw diagrams, mix languages. A regular OCR system reads all of it as one stream and feeds that to grading — which is wrong, because it grades the scratch work along with the answer.

**Industry context (May 2026):** CBSE rolled out **OSM (On-Screen Marking)** — a digital marking workflow where teachers mark scanned pages on screen. Public complaints have been heavy: blurry scans, unexpectedly low marks, "this isn't even my answer sheet." Source: search results from 2026-05-25 on CBSE OSM 2026 controversy.

**Our positioning:** **NOT a teacher replacement.** We are the pre-processing layer that gives teachers a cleaner page (cancelled work removed, valid answers extracted, structured per-region recommendation). Teachers still grade. This sidesteps the "AI grading my child" political risk.

---

## 2. The pipeline (3 stages, decoupled)

```
   raw page image
        │
        ▼
   STAGE 1: DETECTION — find cancelled regions, return bounding boxes
        │
        ▼
   STAGE 2: MASKING — paint over cancelled regions so OCR ignores them
        │
        ▼
   STAGE 3: OCR — read what's left
        │
        ▼
   structured output (per-region label + recommendation + clean text)
```

**Why decoupled:** any stage can be swapped without touching the others. New OCR model? Only Stage 3 changes. Better detector? Only Stage 1. This is intentional — minimize blast radius of any single change.

**Defensible reasoning:** monolithic AI pipelines sound elegant but are catastrophic to debug. Stage decomposition is standard practice in ML engineering.

---

## 3. Detection (Stage 1)

### What we do
Run Qwen 2.5-VL-72B (via OpenRouter) on each raw page with a structured prompt that returns 6-class bounding boxes:
- `crossed_out` — single line struck through text
- `cancelled_work` — larger region (paragraph or full question) with X marks
- `scribbled_out` — text obscured by overlapping pen strokes
- `overwritten` — student wrote new content on top of old
- `unclear` — ambiguous, needs human review
- `valid_answer` — the student's final intended answer

Output: YOLO-format labels in `data/labels_v2/<stem>.txt`.

### Concepts in this stage

**Bounding box (bbox):** rectangle defined by 4 numbers `(x1, y1, x2, y2)` — top-left and bottom-right corners in pixel coordinates. Simplest possible way to localize a region.

**YOLO label format:** bbox normalized to [0,1] and stored as `(class_id, center_x, center_y, width, height)`. Normalization makes labels resolution-independent. Used because YOLO is a popular detector format and we may train one ourselves later.

**VLM (Vision-Language Model):** a model trained on (image, text) pairs that can take an image as input and produce structured text output. Examples in this project: Qwen 2.5-VL (open weights, Alibaba), Claude Sonnet 4.6 (closed weights, Anthropic), Chandra OCR 2 (open weights, Datalab).

### Why Qwen 2.5-VL-72B (and not a trained detector)

**Custom detector** (YOLO, Faster R-CNN, DETR): needs thousands of labeled images. We have 100. Won't work.

**VLM-as-labeler:** pretrained on billions of (image, text) pairs. Can zero-shot label "find the cancelled work in this image" with a prompt. No training data needed.

This is the standard modern approach when you don't have a labeled dataset. The VLM's labels then become the training data for a custom detector later, if needed.

### Why Qwen and not Sonnet for detection

| Aspect | Qwen 2.5-VL-72B | Sonnet 4.6 |
|---|---|---|
| Per-page cost | ~$0.001 | ~$0.0075 (~7-8× more) |
| Bbox output quality | Strong | Probably slightly better |
| 6-class disambiguation | Decent | Probably better, marginally |
| Cost for 100 pages | ~$0.10 | ~$0.75 |

Honest answer: **Sonnet would probably be marginally better at detection too, but detection wasn't our bottleneck.** The known failures in [rough.txt](rough.txt) were mostly mask coverage (kk_004) and prompt issues (kk_010), not detection accuracy. The one detection-quality issue (kk_052: Qwen bbox covered too much) is fixable with a $1 re-label experiment using Sonnet — worth doing later but not blocking.

---

## 4. Masking (Stage 2)

### What we do
For each Qwen-labelled cancelled region, paint over the ink so the downstream OCR model can't read it. Three approaches considered:

### 4a. White-fill (original, abandoned)
Paint cancelled regions pure white. Sonnet sees a hard white rectangle and **hallucinates content into it**. This is exactly what happened on `kk_004`: Sonnet wrote "diagonal lines drawn on lined notebook paper" describing a diagram that wasn't there.

### 4b. cv2.inpaint (current default)
OpenCV's `cv2.inpaint` with the **TELEA** algorithm (Fast Marching Method):
- Find the boundary of the masked region
- Walk inward from the boundary, painting each pixel with a weighted average of nearby known pixels
- Result: smooth paper-texture fill, no hard edges

**Why this works:** the OCR model sees something that looks like blank paper, not a "deliberately hidden region." It transcribes only what's actually visible without trying to recover hidden content.

**Defensible reasoning:** image inpainting is a 30-year-old technique (Bertalmio et al., 2000). TELEA is its 2004 refinement (Telea, 2004). Well-understood, deterministic, runs in microseconds. No model, no GPU.

### 4c. SAM2 (Segment Anything Model 2, optional)
Meta's promptable segmentation model. Takes a bbox as input and returns a **pixel-precise mask** of "the object" in that bbox — not just the rectangle, but the actual ink strokes.

A/B-tested via `MASK_STRATEGY=sam2` env var:
- **kk_010**: SAM2 helped — math notation `√3` preserved instead of getting garbled to `sqrt(3)` / `13`
- **kk_052**: SAM2 hurt — Qwen bbox covered too much, so SAM2's precise mask covered the math content the student wanted graded

**Lesson:** SAM2's strength (pixel-precision) becomes a weakness when the upstream bbox is sloppy. Garbage in, garbage out. Kept as an opt-in tool, not a default.

### Why SAM2 and not SAM3 (the newer version)
SAM3 has a hard dependency on **Triton** (a CUDA-specific GPU kernel library) — doesn't run on Apple Silicon (Mac M-chips). Also has a known PyTorch MPS bug with `pin_memory()`. **SAM3 doesn't run on a Mac M4.** That's a hard constraint, not a preference. Sources: HuggingFace discussion thread on `facebook/sam3`, Ultralytics issue #22954.

---

## 5. OCR (Stage 3)

### What we do
Run Claude Sonnet 4.6 (via OpenRouter) on the inpainted image with a prompt that includes the explicit list of cancelled bboxes. Sonnet returns plain-text transcription excluding cancelled regions.

### Concepts in this stage

**Frontier model:** closed-weights, API-only model from a major lab. Examples: Claude Sonnet 4.6, GPT-5, Gemini 2.5. You can't see or modify the weights. You can't fine-tune. You pay per API call. State-of-the-art accuracy on most tasks.

**Open-source / open-weights model:** weights available on HuggingFace. You can run locally, fine-tune, modify, distil into. Zero per-call cost after deploy. Usually slightly less accurate than frontier on broad tasks; sometimes BETTER on narrow specialised tasks.

**Hallucination:** when a model fills ambiguous input gaps with plausible-sounding content that isn't there. kk_004's invented diagram description is a textbook example. Mitigation = remove the ambiguity from the input (inpaint instead of white-fill; explicit bbox list in prompt).

### Why Sonnet 4.6
- Best-in-class handwriting OCR accuracy
- Constant background improvements (Anthropic ships new versions)
- Multilingual including Hindi/Devanagari
- ~$0.0075 per page — manageable for our scale

### The frontier-vs-open-source tension
User strongly prefers frontier models for high-stakes use (student marks). This is defensible. The exception is **Chandra OCR 2** (see §6) — an open-source model purpose-built for OCR that beats some frontier models on OCR-specific benchmarks. Testing Chandra is a research experiment, not a default substitution.

---

## 6. Chandra OCR 2 (the Phase B research target)

### What it is
Open-source OCR model from Datalab, released March 2026. Based on Qwen 3.5 multimodal architecture (`Qwen3_5ForConditionalGeneration`). ~7 billion parameters. Specialised for document/handwriting OCR.

### Published benchmarks (Datalab, March 2026)
- **85.9% on olmocr-bench** (state-of-the-art for open-source)
- **77.8% average across 43 languages**
- **Beats Gemini 2.5 Flash and GPT-5 Mini by 10-17 points** on OCR specifically

### Why this matters
Generalist frontier models are best on broad tasks. But for **narrow tasks** like OCR, a purpose-built open-source model can outperform them. Chandra is the test case for that hypothesis on our pages.

### Phase B protocol (research only)
1. Run Chandra off-the-shelf on the 96-page golden set, score CER vs Sonnet output
2. LoRA fine-tune Chandra on the 96 (image, sonnet_text) pairs
3. Re-run fine-tuned Chandra on held-out 10 pages, measure CER improvement vs step 1

Output is *data*, not a production decision. We're not committing to ship Chandra; we're measuring whether fine-tuning closes the gap to Sonnet.

---

## 7. Distillation (the Phase B technique)

### Teacher-student knowledge distillation
- **Teacher:** big, expensive, accurate model (Sonnet 4.6)
- **Student:** smaller, cheaper, faster model (Chandra OCR 2)
- **Distillation:** train the student to mimic the teacher's outputs

You can't fine-tune Sonnet (Anthropic doesn't expose weights). You CAN fine-tune Chandra. The student inherits accuracy from the teacher (up to the student's capacity ceiling) and inherits cheapness from being smaller.

### LoRA (Low-Rank Adaptation)
A technique to fine-tune a large model by adding a tiny number of new parameters (the "rank-16 adapter") instead of updating all 7 billion weights. Saves ~99% of memory and compute vs full fine-tuning. The base model weights stay frozen.

**How it works conceptually:** instead of modifying weight matrix W (7B params), add a small matrix `A × B` (rank=16, so far fewer params) that gets added to W during forward pass. Train only A and B. Pioneered by Hu et al. (2021).

**Practical hyperparameters we'll use:**
- Optimizer: AdamW (Adam with weight decay)
- Learning rate: 5e-5 with cosine decay
- Batch size: 4 (small because the model is big)
- Epochs: 3 (limited data, don't overfit)
- Rank: 16 (standard for VLMs)
- Precision: bf16 mixed precision (half the memory of fp32, more numerical stability than fp16)

### Why distillation is research, not production for us
Distillation produces a student that's *approximately* as good as the teacher, never quite identical. For high-stakes use (student marks), even a 1-2% accuracy regression matters. We're experimenting to see what the gap is.

---

## 8. Evaluation — the most important infrastructure

### CER (Character Error Rate)
**The industry-standard OCR metric.** Definition:

```
CER = (Substitutions + Deletions + Insertions) / N

where N = number of characters in the reference text
```

Based on **Levenshtein edit distance** (the minimum number of single-character edits to turn the predicted text into the reference).

**Benchmarks:**
- Production-grade printed OCR: CER < 2%
- Good handwriting OCR: CER 2–8%
- Bad: CER > 10%

### WER (Word Error Rate)
Same formula as CER but on whole words. Secondary metric. Useful for catching word-boundary mistakes (e.g., `"Smth"` vs `"Smith"` — CER says 1 error, WER says 1 full-word error).

### Why NOT F1 for OCR
F1 treats text as a bag of tokens — it ignores order. `"x + y = 10"` vs `"10 = y + x"` would score perfectly on F1 but is clearly different output. **F1 is wrong for OCR.**

### Why NOT BLEU for OCR
BLEU is a machine-translation metric measuring n-gram overlap with a brevity penalty. Sometimes used for OCR but it's less interpretable than CER, and not the convention. CER's "edits per character" framing maps directly to OCR errors.

### Our eval harness
`tests/eval_harness.py` — a script that takes two directories of OCR outputs and produces CER/WER per page + aggregate stats. **This is our regression test suite.** Every model change is scored against the golden set. No change ships if it regresses CER.

Implementation uses the `jiwer` library (Python).

### The golden reference set
`outputs_text_v1_golden/` — 96 pages of Sonnet 4.6 output that we trust enough to score everything else against. Every Phase B change is measured by CER vs this directory.

**Why "v1_golden" not "ground truth":** Sonnet isn't perfect; we accept its quality as a practical anchor. When we have human-verified labels later (e.g., teacher feedback), that becomes "v2_golden." This versioning is intentional.

### Sentinel pages
`kk_004` and `kk_010` — the two pages [rough.txt](rough.txt) called out as known-hard cases. The eval harness always prints their per-page numbers, so regressions on them are immediately visible. Any pipeline change must not regress these.

---

## 9. Engineering decisions

### OpenRouter
Third-party API gateway that proxies requests to many model providers (Anthropic, Google, OpenAI, open-source) behind a single API key. Used because:
1. Test multiple models with one bill (Qwen-vs-Sonnet comparison)
2. Single SDK / API shape — no rewrites when swapping models
3. Pay-as-you-go, no commitment

### Mac MPS (Metal Performance Shaders)
Apple's GPU API for M-series chips. PyTorch supports MPS as a device alongside CUDA. We use `device='mps'` to run SAM2 (and planned: Chandra) on the Mac M4's GPU. ~10× faster than CPU.

### Modal (NOT used in research mode)
Serverless GPU platform. Decorate a Python function with `@stub.function(gpu="L4")` and Modal spins up a container with that GPU on demand. Pay per second. Considered for production but **not used in Phase B** because we're in research mode — Mac M4 is sufficient.

### Conda environments
The `examocr` conda environment is our sandboxed Python install (Python 3.10). Locking dependencies prevents "works on my machine" problems. New packages added during this project: `jiwer` (CER scoring), `chandra-ocr[hf]` (Chandra inference wrapper).

### Image preprocessing (built, not yet plumbed)
`scripts/preprocess_page.py` — deskew (rotation correction via projection-profile maximization), illumination normalization (subtract background gradient), contrast stretching (CLAHE), optional 2× upscale. Library + CLI.

Currently NOT plumbed into the active pipeline because operations like deskew and upscale change image dimensions, which would invalidate existing Qwen bboxes. To plumb in, we'd need to re-run Qwen on preprocessed images — a $1 redo that's worthwhile but not yet done.

---

## 10. Defensible reasoning Q&A

### "Why are you using Sonnet at $0.0075/page instead of a cheap model?"
Because student marks. Accuracy is the constraint. Cheap-model-with-routing fails silently — the cheap model produces a confident wrong answer and the router doesn't know. We considered it and rejected it. We're testing Chandra (open-source, OCR-specialised) as a controlled experiment, not a default.

### "Why did you spend time on cv2.inpaint when SAM2 is better?"
cv2.inpaint took 30 minutes and fixed kk_004. SAM2 took a day to set up and has a real trade-off (helps kk_010, hurts kk_052). Both are now options. Engineering effort scaled with value delivered.

### "Why didn't you train your own OCR model from scratch?"
We have 100 pages. Training an OCR model from scratch needs tens of thousands. Either we'd collect that data (expensive, slow) or fine-tune a pretrained model — which is exactly what Phase B does.

### "What stops your output from getting worse over time?"
The eval harness with the golden reference set. Any change that drops aggregate CER or regresses a sentinel page (kk_004, kk_010) is caught automatically.

### "How do you know your golden set is correct?"
We don't, completely. It's Sonnet's output on the masked pages — Sonnet is excellent but not perfect. We accept it as a practical ground truth because no better labels exist yet. When we have human-verified labels (e.g., teacher feedback in production), we upgrade to v2_golden and re-evaluate.

### "What about Hindi?"
Our 100-page corpus is mostly English with some math. Chandra and Qwen2.5-VL both support Hindi/Devanagari at the model level. We plan to test Hindi when we have Hindi pages — not before. Premature optimisation.

### "Why not Tesseract / Google Document AI / AWS Textract / ABBYY?"
- **Tesseract:** pre-LLM era, terrible at handwriting
- **Google Document AI:** decent at Hindi printed text, weak handwriting, vendor lock-in
- **AWS Textract:** no real Hindi handwriting
- **ABBYY:** legacy enterprise, expensive licensing

None of them model "cancelled vs valid" as a concept. They just OCR. We add a layer above that.

### "What's your blast radius if something goes wrong?"
Each pipeline stage is independent. If detection breaks, only Stage 1 needs a fix. If OCR breaks, only Stage 3. The eval harness catches regressions before they ship. Sentinel pages flag specific known-hard cases.

---

## 11. Project artifacts (current state)

**Code:**
- `scripts/extract_text.py` — main OCR pipeline (mask + Sonnet)
- `scripts/label_with_qwen.py` / `label_with_qwen_v2.py` — Qwen labeling
- `scripts/preprocess_page.py` — image preprocessing (library + CLI, unused yet)
- `src/preprocessing/sam_mask.py` — SAM2 wrapper
- `tests/eval_harness.py` — CER/WER scorer
- `scripts/chandra_baseline.py` — **shipped** (Phase B1 run completed 2026-05-27)
- `scripts/finetune_chandra.py` — (planned, Phase B2)

**Data:**
- `data/labels_v2/` — 96 Qwen v2 labels (6-class YOLO format)
- `outputs_text/` — legacy pre-Phase-A baseline (white-fill, has hallucinations)
- `outputs_text_v1_golden/` — current golden set (inpaint + bbox-aware prompt)
- `outputs_text_v1_sam2_subset/` — 5-page SAM2 A/B test
- `outputs_text_chandra_baseline/` — Chandra B1 outputs (57/96 partial; mean CER 2292% vs Sonnet golden)
- `data/yolo/` — YOLOv11 training dataset for future detection student
- `scratch_dataset_batch_001_improved/` — 1000-row dataset from employer (2026-05-27), Gemini-3-Flash/Pro transcripts included

**Documentation:**
- [README.md](README.md) — project entry point, structure, current state
- [Handwriting_Scratch_Problem_Statement.md](Handwriting_Scratch_Problem_Statement.md) — original brief, frozen
- [CONCEPTS.md](CONCEPTS.md) — this file (concept glossary + decision rationale, append-only)
- [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) — chronological experiment journal, append-only
- [handoff.md](handoff.md) — short-form session-to-session state, overwritten often
- [rough.txt](rough.txt) — user's running observations on outputs

---

## 12. Open questions / future decisions

- **Modal credits from employer (~$25-50)?** Pending an ask. Needed to run Phase B2 LoRA fine-tune on cloud GPU. Mac M4 is too slow (B1 took 16 hours) and OOMs on long runs.
- **Sonnet relabel of the new 1000-row dataset (~$15)?** Recommended for consistency with `outputs_text_v1_golden/`. Alternative: trust the existing Gemini 3 Flash/Pro transcripts that ship with the dataset.
- **`scripts/chandra_baseline.py` fixes before next run:** add `max_new_tokens` cap (e.g. 800) to bound generation; restart the process every ~50 pages to avoid MPS OOM.
- **Spot-check Gemini transcripts** on a handful of images before committing the Sonnet relabel budget.
- **Re-label with Sonnet for tighter bboxes?** ~$1 experiment. Could fix kk_052 SAM2 over-mask issue. Worth doing before Phase B2 fine-tune.
- **Plumb preprocessing into the pipeline?** Requires re-running Qwen on preprocessed images. Useful when we expand to phone-scanned pages with rotation/shadow.
- **Hindi corpus?** Need ~1K Hindi exam pages to test the multilingual aspect properly. Not yet available.
- **YOLO detection student?** Training paused at epoch 5/100 with a path bug. Resume to replace the Qwen API call for free local detection at inference. Currently in `runs/detect/runs/detect/tier1_baseline/` (double-nested path bug).
- **What does "ship Chandra" actually require?** TBD until we see B2/B3 numbers from a real fine-tune.

---

## 13. Continuous improvement — the data flywheel

> **Architecture context:** this section assumes the **perceive → judge** pipeline (a frozen perceiver for OCR + a small trainable judge for intent), which superseded the detect → mask → OCR architecture in §2–5. See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) (2026-05-29/30) for the transition and the 8-case validation.

A model only stays good if it keeps learning from real usage. Cursor learns from accepted/rejected completions; voice-to-text learns from how users fix transcripts. Our equivalent is the **teacher reviewing the page**, and the key insight is:

**The teacher's correction IS the training label.** When a teacher edits the transcript, flips a keep/ignore decision, or resolves a `manual_review` flag, that action is a free, human-verified gold label produced as a byproduct of normal grading. The `manual_review` cases are the highest-value labels — they are exactly the cases the model was unsure about.

### The loop

```
exam page ─▶ perceiver (frozen) → judge (LoRA v_n) → output + flags
                                │ shown to teacher
                                ▼
        TEACHER edits transcript / flips decisions / resolves flags
                                │  LOG (image, model_output, teacher_final)
                                ▼
        DATA STORE — corrections accumulate
            derive training pairs from diffs; curate
                                │  every N corrections / monthly
                                ▼
        RETRAIN judge LoRA adapter (supervised) on
        Sonnet-seed + teacher corrections
                                │
                                ▼
        EVAL GATE: score v_{n+1} vs frozen gold + sentinels;
        ship only if no regression → canary 5% → promote
                                │
                                └──▶ repeat (model improves each cycle)
```

### The techniques (stages, and which are engineering vs ML)

| Stage | Technique | Eng / ML |
|---|---|---|
| **Capture** | Feedback instrumentation: log `(image, model_output, teacher_final)` per reviewed page | Engineering |
| **Derive** | Diff model output vs teacher final → clean labeled pairs | Engineering |
| **Curate** | Dedup, noise filtering, class balance, **active learning** (prioritize low-confidence / `manual_review`) | Data/ML |
| **Train** | **Supervised fine-tuning** (LoRA / QLoRA) on accumulated pairs | ML |
| **Gate** | Regression eval vs a *frozen* gold set + sentinel pages (kk_004, kk_010, 0835, 0928) | ML |
| **Deploy** | Versioned adapters, canary/shadow rollout, one-click rollback | MLOps |

**The hard parts are Capture and Gate, not Train.** Logging corrections cleanly and refusing to ship a regression is most of why flywheels succeed or fail. The retraining itself is routine.

### Why supervised fine-tuning, not RL

Our task has **ground truth** (the teacher's corrected transcript is objectively right). When you have ground truth, supervised fine-tuning (SFT) is simpler, cheaper, and better than reinforcement learning. RL/RLHF is for optimizing *preferences* where there is no single correct answer (chat tone/helpfulness).

- **Use now:** SFT on teacher corrections.
- **Only if we ever collect preference data** ("teacher preferred transcription A over B"): **DPO** (Direct Preference Optimization) — preference learning without full RL. Not needed yet.
- **RAG / few-shot retrieval:** a cold-start crutch only — retrieve similar labeled examples into the judge prompt before there's enough data to fine-tune, or as a no-retrain improvement path. Not a core technique here.

### What actually gets retrained (a consequence of the split architecture)

- **Judge errors** (wrong keep/ignore — the 0928 Q4 type) → retrain the **judge LoRA adapter**. This is the main flywheel and it moves fast on small data.
- **OCR errors** (e.g. RHS→RMS) come from the **frozen perceiver**, which we deliberately do not fine-tune. They accumulate as a separate dataset that either justifies a **base-model upgrade** (newer Qwen3-VL) or, eventually, a **perceiver adapter** once volume justifies it.
- Net: intent (our novel value) sharpens quickly; OCR (a commodity) improves for free as base models advance.

### Two phases (this also solves cold-start)

- **Phase 1 — pre-launch (no teacher data):** Sonnet 2-call is the teacher; it generates seed labels → train judge v1.
- **Phase 2 — production (teacher corrections flowing):** real teachers replace Sonnet as the label source (higher quality — true human ground truth). Retrain v2, v3, …; Sonnet remains only as an escalation fallback for low-confidence cases, and that escalation rate drops as the judge improves.

The first brick is **Capture** — if corrections aren't logged from day one, there is no data to learn from later. Defining the correction-logging schema and having the teacher UI write it on every review must come before anything else in this loop.

---

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-05-26 | Initial version | Phase A complete; documenting all decisions made through this point |
| 2026-05-27 | Added Phase B1 results, new 1000-row dataset, README.md + EXPERIMENT_LOG.md cross-references; updated §11 artifacts list and §12 open questions | Phase B1 finished (Chandra off-the-shelf scored vs Sonnet); employer provided new dataset; documentation system extended to 3-file pattern |
| 2026-05-30 | Added §13 Continuous improvement — the data flywheel (correction-as-label loop, techniques table, SFT-not-RL rationale, split-architecture retraining, two-phase cold-start) | Designed the continuous-learning strategy for improving the perceive→judge pipeline over time |
