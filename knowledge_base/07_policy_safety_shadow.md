# 07 - Policy, Safety & Shadow Mode

## The governing principle: asymmetric error cost
- **Miss a cancellation** = grader/VLM sees struck-out work. Cheap, recoverable.
- **Hide a valid answer** = possible wrong grade. **Dangerous.**
Therefore optimize **precision on what we auto-mask + abstain when unsure**, NOT recall.

## The policy engine (code + JSON, not a model)
Takes detector output `{label, box, confidence}` per page -> a decision per box:
- `crossed_out`/`scribbled_out`/`large_cut` AND calibrated-confidence >= per-class threshold -> **mask**
- `overwritten`/`unclear` -> **review** (never auto-mask in v1)
- `valid_answer` -> **keep** (also a veto)
- below threshold -> **review/ignore**
- vetoes: mask box overlapping a valid_answer -> review; mask area too large -> review.
Thresholds come from the calibration sweep (see `06`). It's a `policy.json` + a function - explainable, no retraining.

## Offline evaluation vs shadow mode (do not confuse)
| | Offline product eval | Shadow mode |
|---|---|---|
| Runs on | hand-labeled frozen set | new real production pages |
| Ground truth | yes | no |
| Judged by | exact metrics vs labels | human spot-check + OCR before/after |
| Answers | safe on labeled data? | safe on the real stream before go-live? |
Order: offline first (cheap, exact - this is where thresholds are chosen), then shadow (real, no labels).

## Product metrics (the ones that matter)
`valid_answer_hidden_rate` (target ~0, THE safety number) - `auto_hide_recall` (usefulness) - `auto_hide_precision` - `manual_review_per_page` (human load) - `mask_area/page`. Plus valid-answer **coverage** and mask-box **purity**, not just IoU (a thin strike can have low IoU but still cover real text).

## Review-data flywheel
Human decisions on routed cases (overwritten/unclear/low-conf/vetoes) are gold:
1. **New training labels** for the weak classes (active learning - most label-efficient).
2. **Tune thresholds** via override rates.
3. Build the **hard-set** (regression guard).
4. Decide the `overwritten` question (mask vs keep) from real data.
Loop: route -> human decides (mask/keep + corrected label) -> log structured -> fold into training + hard-set -> retrain on cadence -> gate on frozen test.
**Caveat:** review data is biased (only uncertain cases) - great for fixing weak spots, but measure overall progress on a separate representative/audited set, not on review data.
