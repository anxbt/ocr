# 09 - Teammate's roadmap_v2 - Analysis

Location: `~/Downloads/roadmap_v2/` (11 modular files). Built on top of our handoff (cites our metrics as baseline evidence). Read first: `10_cross_research_critique...md` then `01_v2_modular_roadmap.md`.

## What it is
A **critic-driven, falsifiable, modular rebuild** of our roadmap. Converged on the **same core principle** (safety-first, mask only obvious cancellations, never hide a valid answer, low cost) - then added rigor.

## Two real reframes vs ours
1. **"Mask before OCR," not "hide from grader."** Positions the detector as preprocessing that cleans noise before the OCR/VLM, and ties success to **"does masking improve OCR/grading enough to justify the stage?"** (measurable). Sharper than our "grader sees a clean page."
2. **Decision gates + falsifiability, not phases.** Gates A-G each with pass criteria + a falsification test (every belief has a way to be proven wrong). vs our time/activity phases.

## What it adds that ours lacked (adopt these)
- **Coordinate/mask correctness as a first-class gate** (round-trip tests, original-pixel coords) - a real gap in ours ("a good model with bad coordinates is dangerous").
- **OCR-benefit measurement** (before/after masking) - ties the project to its actual payoff.
- **Richer evaluator** (valid-answer coverage + mask-box purity, false-hide area) beyond IoU.
- **Concrete contracts** (policy JSON, prediction/mask JSON schemas) for multi-agent coordination.
- **External grounding** with live sources (Modal pricing, RF-DETR export constraints, SSOD papers).
- Edge-case taxonomy + hard-set.

## Fair criticisms it makes of our roadmap (all valid)
RF-DETR-over-YOLO is a +0.0015 near-tie; "1024 will pull ahead" is extrapolation; "~1c/1000 pages" unproven; "pseudo-labeling biggest multiplier" dangerous if localization poor. These match our own honesty corrections.

## Honest caveats about v2
Process-heavy (11 files, many deliverables) - risk of the framework becoming the work. It's a plan layer; our handoff is the evidence + plain-English layer. They complement.

## Recommendation
Merge, don't compete: adopt v2's **gates + falsification + coordinate tests + OCR-benefit measurement + contracts**; keep our **measured evidence + honesty log + plain-English**; align on one shared schema (labels, xyxy original-pixel coords, prediction JSON).
