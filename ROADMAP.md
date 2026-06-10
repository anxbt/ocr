# Production Roadmap — Cancelled-Region Detector

**Date:** 2026-06-05 · **Owner:** Rishav · **Model:** RF-DETR (front-runner) · **Status:** working proof-of-concept → productionizing

> Number discipline: figures are tagged **[verified]** (measured this session) or **[unverified]** (estimate / inherited — must be confirmed before we plan around it).

---

## 0. Where we actually are (honest snapshot)

| Item | Value | Source |
|---|---|---|
| Labeled pages (unique) | 1,494 | [verified] |
| Frozen split | 1,195 / 149 / 150 | [verified] |
| RF-DETR-medium, val mAP@50-95 | 0.186 (@768px) | [verified] |
| Test recall (class-aware, conf 0.25) | ~54% overall | [verified] |
| Per-class test recall | large_cut 73% · scribbled 62% · crossed 56% · valid_answer 51% · **overwritten 17% · unclear 0%** | [verified] |
| Compression robustness (800px + JPEG q35) | only ~2–4% drop | [verified] |
| Unlabeled pool for pseudo-labeling | **~3,000–5,000 full pages [unverified]** — raw scratch batches ~5–6k before dedup; MCQ crops (5,857) and SMHD (520) excluded (wrong modality / external) | [unverified] |

**Honest read:** a real, useful proof-of-concept — **not** production-ready. Main weaknesses: moderate recall, and `overwritten`/`unclear` essentially fail (rare + tiny marks).

---

## Guiding principles (and why)

1. **Safety over accuracy — the error costs are asymmetric.** Missing a cancellation = the grader sees struck-out work (cheap, they ignore it). Hiding a *valid* answer = a possible wrong grade (dangerous). **Why it matters:** it flips the optimization target from "high recall" to "high precision on what we auto-hide + abstain when unsure." This is the single most important design decision.
2. **The frozen 150-page test set is the only judge.** No model/policy ships if it regresses on it. **Why:** prevents fooling ourselves with cherry-picked or leaked numbers.
3. **Human-in-the-loop is both the fallback and the fuel.** Ambiguous cases → a human; their corrections → new training data. **Why:** lets us ship before the model is great, and makes it improve over time.
4. **Don't force the detector on the ambiguous tail.** `overwritten`/`unclear` are routed to humans, not predicted. **Why:** the model structurally can't see them (0–17% recall, too rare/subtle); forcing it wastes effort and adds risk.

---

## Phase A — Safe v1 (≈1–2 weeks)

**Goal:** a version safe enough to put in front of graders — never silently hides a valid answer — and useful enough to auto-hide the obvious cancellations. Bar = **safe + useful, not high mAP.**

| # | Task | Why this approach |
|---|---|---|
| A0 | **Inventory + dedup the unlabeled pool; label-quality spot-audit (~50–100 pages).** | We just found the "8k" figure was unverified. Get the *real* count before planning data work. And if our labels are noisy (4 reviewers built the set), that **caps** achievable accuracy — must know before blaming the model. |
| A1 | **Full-resolution (1024px) + production-augmentation training run (~$40).** Augment with JPEG-quality jitter, downscale jitter, perspective/rotation, brightness/contrast, light blur. | Resolution is the **measured** dominant lever (3 epochs @768 ≈ 100 @500). Augmentation matches real phone→S3 uploads (so it's robust) **and** regularizes a small dataset (so it generalizes). |
| A2 | **Product-metric eval harness:** report *valid-answer-hidden rate* (target ≈0), *cancellation auto-hide rate*, *manual-review volume*, plus per-class precision–recall curves. | mAP is a proxy. The business cares about "do we ever hide a real answer" (danger) and "how much do we auto-clean" (value). Measure those directly to set safe thresholds. |
| A3 | **Precision-first decision policy + abstain.** Per-class confidence thresholds tuned for precision; `large_cut`/`scribbled` auto-hide only when very confident; `overwritten`/`unclear` → always manual_review; below threshold → show + flag (never hide). Calibrate confidences. | Implements the cost-asymmetry principle. **This is what turns a mediocre 0.19-mAP detector into a safe, useful assistant today** — without waiting for a better model. |

**Exit gate:** on the frozen test, valid-answer-hidden ≈ 0 **and** auto-hide covers a meaningful share of cancellations. → pilot-ready assistant.

---

## Phase B — Close the gap (≈2–4 weeks)

**Goal:** materially better recall on strong classes, a decision on the weak classes, a deployed batch service + monitoring → run a real pilot.

| # | Task | Why this approach |
|---|---|---|
| B1 | **Pseudo-label the (now-inventoried) unlabeled pool.** Keep only high-confidence predictions on *strong* classes; retrain on real + pseudo (pseudo down-weighted). | Biggest cheap data multiplier; semi-supervised gains are well-documented in low-label regimes. **Caveat:** won't help `unclear`/`overwritten` (model can't see them → won't label them) and can amplify bias → conservative threshold + a human-verified slice. |
| B2 | **Targeted labeling of weak classes (active learning); decide `unclear`.** Label pages where the model is uncertain or where these classes occur. Likely **drop `unclear` as a detector class** → make it a policy bucket. | Rare classes fail from scarcity; targeted labels are the efficient fix. Don't keep a class the model structurally can't learn (0% recall) — handle "ambiguous" by routing, not prediction. |
| B3 | **Deployment:** export ONNX/TensorRT; GPU batch service (S3 → deskew/resize → detect → policy → regions); confidence calibration; monitoring (confidence histograms, drift, override capture); model registry with frozen-test release gate; human-review queue. | This is the non-ML half a pilot needs. Batch fits the workload (~1¢/1,000 pages, estimate); monitoring catches drift; the gate prevents shipping regressions. |
| B4 | **Pilot — shadow mode first, then assistive.** Shadow: model runs, graders don't see hides; we log what it *would* hide vs what they cancel. Then assistive: graders see hides + can override. | Shadow mode measures **real-world** precision/recall with **zero risk** — it never hides anything live, so we confirm the dangerous error is ~0 before exposing graders. |

**Exit gate:** pilot shows low override rate, ~0 valid-answer-hidden incidents, positive grader feedback (time saved). → scale.

---

## Phase C — Scale + flywheel (ongoing)

**Goal:** the system keeps improving from real usage, safely.

| # | Task | Why this approach |
|---|---|---|
| C1 | **Data flywheel.** Capture grader overrides (un-hide = false-positive correction; "missed cancellation" = false-negative) → periodic retrain, gated on frozen test. | The product generates its own labeled data — the durable moat and cheapest path to sustained gains. |
| C2 | **Drift monitoring + retrain cadence.** Alert on prediction-distribution shift; retrain on drift or enough new labels. | Real distributions change (new schools, paper, pens); catch and adapt before quality silently drops. |
| C3 | **Frozen-test discipline + growing golden hard-set.** | Locks quality; a curated hard-case set prevents regressions on known-tricky pages. |
| C4 | **Cost/latency at scale:** batching, autoscaling, **carefully-tested** INT8, maybe distillation. | Scale economics. Note: RF-DETR loses more accuracy to INT8 than CNNs — measure before trusting it. |
| C5 | *(Optional)* a cheap second-stage classifier, or a small VLM **only on the low-volume manual_review queue.** | Only the hard tail needs more power; its low volume keeps cost acceptable without breaking the "no VLM at scale" constraint. |

**Steady-state gate:** override rate trends down, drift is caught, each retrain holds-or-improves on the frozen test. **Guard against** the flywheel reinforcing the model's own bias → keep a *separate, human-audited* eval set not sourced from the flywheel.

---

## Key decisions & the reason behind each

| Decision | Why | Alternative rejected |
|---|---|---|
| **RF-DETR over YOLO** | Designed for small custom datasets; still improving with resolution while YOLO plateaued; Apache-licensed (ship-safe). | YOLO — near-tie now, but plateaued + AGPL. Kept as CPU/edge fallback. |
| **Detector + rule, no VLM at inference** | Cost: ~1¢/1,000 pages vs ~1,000× more for a VLM per page. | VLM-per-page — too expensive at scale. |
| **Precision-first + abstain** | Hiding a valid answer is dangerous; missing a cancellation is cheap. | Recall-maximizing — would hide valid answers. |
| **Drop `unclear` as a detector class** | 0% recall, 19 examples — structurally unlearnable; better as a routing rule. | Keep training it — wastes effort, adds risk. |
| **Pseudo-label strong classes only** | Avoids amplifying the model's blind spots. | Pseudo-label everything — reinforces bias. |
| **Shadow-mode pilot** | Confirms safety with zero live risk. | Straight to live hiding — risks wrong grades. |

---

## Plain-English version (the whole thing, simply)

**What we're building:** a cheap program that looks at a photo of a handwritten exam page and draws boxes around the *crossed-out / scribbled* bits, so a teacher's screen can hide them and the teacher only sees the real answers. A simple rule (not an AI) decides hide / keep / "ask a human."

**The big idea that makes it work sooner:** two kinds of mistakes are *not* equally bad.
- If the program **misses** a scribble → the teacher just sees some crossed-out writing. No big deal; they ignore it.
- If the program **hides a real answer** by mistake → the teacher might grade it wrong. **That's the bad one.**

So instead of trying to catch *everything* (hard, and we're not there yet), we make the program **only hide the stuff it's very sure about, and "show + flag" anything it's unsure of.** That way it's *safe* to use right now, even though it's not perfect — it helps with the obvious cases and quietly asks a human about the tricky ones.

**The plan in three steps:**
- **Step A (1–2 weeks):** Train once more at full image quality (sharper images help a lot), and write the "only-hide-when-sure" rulebook. Result: a version that's *safe* to show real teachers.
- **Step B (2–4 weeks):** Make it genuinely smarter — use the spare un-labeled pages we have to teach it more, hand-label more of the rare cases, and put it online for teachers to try (first "watching only," then "actually helping").
- **Step C (ongoing):** Every time a teacher corrects it, that correction becomes a new lesson, so it keeps getting better on its own.

**Why this order:** teachers get something useful and safe at the end of Step A — we don't make them wait months for a "perfect" model. Then it improves with real use.

**One honesty note:** we earlier said there were "~8,000" spare pages to learn from. That number was never checked and is probably too high — the real figure is unconfirmed (likely a few thousand), and Step B starts by counting it properly before relying on it.
