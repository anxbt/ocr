# 00 · Project Overview

## Goal
Train a **cheap object detector** that, given a photo of a handwritten exam answer page, draws labeled boxes around **cancelled / scribbled / problem regions** (6 types), so a grading UI can hide or flag them. The grading decision (keep / ignore / manual_review) is a **rule lookup on the predicted type — no AI model at run time.**

## Hard constraint
Minimize per-page inference cost. **No VLM (Sonnet/Qwen/Gemini) at run time.** Frontier models offline only (labeling aid, evaluation gold). Source: `SPEC.md` §1.

## Architecture (one line)
`page image → cheap detector → boxes + 1 of 6 types (+confidence) → type→decision rule → hide / keep / human`.

## The 6 classes & decision rule
| Class | Decision |
|---|---|
| crossed_out / large_cut / scribbled_out | ignore_for_grading (hide) |
| overwritten / unclear | manual_review (flag to human) |
| valid_answer | keep_for_grading |

Source: `SPEC.md` §4.

## Status (2026-06-05)
Working proof-of-concept; RF-DETR is the front-runner. **Not production-ready** — see `04_evaluation_findings.md`. Production plan in `05_roadmap.md`.

## Spend to date
~$15–25 of serverless GPU [unverified — estimate from ~2 full sweeps + eval/render jobs on Modal L4; not a billed figure].


---

## Production-system relationship (clarified 2026-06-06)
- The **production system** is the **employer's already-deployed grading/OCR VLM** (Gemini-Flash-class), ~**95%** [unverified - employer-stated]. It reads handwriting, transcribes, and grades. It is **NOT our detector**.
- **Why we build scribble/cancellation detection:** to **lower that production system's error rate** by masking cancelled/scribbled noise *before* the VLM reads it.
- So our **RF-DETR detector is a helper** to the production system, not the production system.
- **Current focus:** RF-DETR only - calibrating its confidence so a masking threshold is reliable (avoids false positives / hiding valid answers). See `06_confidence_calibration.md`.
