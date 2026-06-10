"""Confusion matrix for the CURRENT RF-DETR model on the FROZEN human-labeled test set.

Two framings (a detector has no meaningful True Negative, so we give both):
  A) Per-class DETECTION matrix (6 classes + "background") at raw confidence >= 0.5.
     - "background" column = False Positives (boxed where there's nothing)
     - "background" row    = False Negatives (missed a real region)
  B) Business MASK/KEEP 2x2 (TP/FP/FN/TN) at the certified calibrated threshold (0.54).
     - the version that matches the classic confusion-matrix diagram + business risk.

Inputs (no GPU): runs/calib/calib_dump_m_test.json + runs/calib/calibrators.pkl
Outputs: runs/calib/confusion_matrix.md, confusion_matrix_detection.png, confusion_matrix_decision.png

Re-run this AFTER each retrain (on the same frozen test) to see if the model got better or worse.
"""
import sys
import pickle
from pathlib import Path

sys.path.insert(0, "scripts")
import calibrate_rfdetr as cr
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES, AUTO, VALID, IOU = cr.CLASSES, cr.AUTO_MASK, cr.VALID_IDX, cr.IOU
LAM = 0.54          # certified calibrated threshold (<=2% valid-answer-hidden, 95% conf)
RAW = 0.5           # raw-confidence operating point for the per-class detection matrix
OUT = Path("runs/calib")


def main():
    test = cr.load("test")
    cal = pickle.load(open(OUT / "calibrators.pkl", "rb"))
    NB = len(CLASSES)
    labels = CLASSES + ["background"]

    # ---------- A) per-class detection confusion matrix (raw >= RAW) ----------
    cm = np.zeros((NB + 1, NB + 1), dtype=int)   # rows=predicted, cols=actual; index NB = background
    for rec in test.values():
        gts = [(g[0], g[1:]) for g in rec["gt"]]
        preds = sorted([(p[0], p[1], p[2:]) for p in rec["predictions"] if p[1] >= RAW],
                       key=lambda x: -x[1])
        used = [False] * len(gts)
        for cls_i, _score, box in preds:
            best, bj = IOU, -1
            for gj, (_gc, gb) in enumerate(gts):
                if used[gj]:
                    continue
                v = cr.iou(box, gb)
                if v >= best:
                    best, bj = v, gj
            if bj >= 0:
                used[bj] = True
                cm[cls_i, gts[bj][0]] += 1
            else:
                cm[cls_i, NB] += 1           # FP -> actual background
        for gj, (gc, _gb) in enumerate(gts):
            if not used[gj]:
                cm[NB, gc] += 1              # FN -> predicted background

    # ---------- B) mask/keep decision 2x2 (calibrated >= LAM) ----------
    TP = FN = FP_valid = FP_other = TN = review_gt = 0
    for rec in test.values():
        gts = [(g[0], g[1:]) for g in rec["gt"]]
        masks = [p[2:] for p in rec["predictions"]
                 if CLASSES[p[0]] in AUTO and cr.apply_cal(cal, CLASSES[p[0]], p[1]) >= LAM]
        gt_mask = [gb for gc, gb in gts if CLASSES[gc] in AUTO]
        gt_valid = [gb for gc, gb in gts if gc == VALID]
        review_gt += sum(1 for gc, _ in gts if CLASSES[gc] in ("overwritten", "unclear"))
        for gb in gt_mask:
            if any(cr.iou(mb, gb) >= IOU for mb in masks):
                TP += 1
            else:
                FN += 1
        for gb in gt_valid:
            if any(cr.iou(mb, gb) >= IOU for mb in masks):
                FP_valid += 1
            else:
                TN += 1
        for mb in masks:
            if not any(cr.iou(mb, gb) >= IOU for gb in (gt_mask + gt_valid)):
                FP_other += 1

    mask_recall = TP / (TP + FN) if (TP + FN) else 0.0
    valid_hidden = FP_valid / (FP_valid + TN) if (FP_valid + TN) else 0.0
    specificity = TN / (TN + FP_valid) if (TN + FP_valid) else 0.0
    mask_prec = TP / (TP + FP_valid + FP_other) if (TP + FP_valid + FP_other) else 0.0

    # ---------- detection heatmap ----------
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NB + 1)); ax.set_yticks(range(NB + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("ACTUAL (ground truth)"); ax.set_ylabel("PREDICTED (model)")
    ax.set_title(f"RF-DETR per-class detection matrix (test, raw>={RAW}, IoU {IOU})")
    for i in range(NB + 1):
        for j in range(NB + 1):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix_detection.png", dpi=140); plt.close()

    # ---------- decision 2x2 ----------
    fig, ax = plt.subplots(figsize=(7, 5)); ax.axis("off")
    cells = [[("TP", TP, "#1f8a3b"), ("FP  (hid a real answer)", FP_valid, "#c0392b")],
             [("FN  (missed a scribble)", FN, "#d98a1f"), ("TN", TN, "#1f8a3b")]]
    for r in range(2):
        for c in range(2):
            name, val, col = cells[r][c]
            ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, facecolor=col, alpha=0.18, edgecolor=col, lw=2))
            ax.text(c + 0.5, 1 - r + 0.62, str(val), ha="center", va="center", fontsize=26, weight="bold", color=col)
            ax.text(c + 0.5, 1 - r + 0.28, name, ha="center", va="center", fontsize=10, color="#333")
    ax.text(0.5, 2.08, "should MASK\n(cancellation)", ha="center", fontsize=10, weight="bold")
    ax.text(1.5, 2.08, "should KEEP\n(valid answer)", ha="center", fontsize=10, weight="bold")
    ax.text(-0.08, 1.5, "we MASKED", va="center", ha="right", rotation=90, fontsize=10, weight="bold")
    ax.text(-0.08, 0.5, "we KEPT", va="center", ha="right", rotation=90, fontsize=10, weight="bold")
    ax.set_xlim(-0.5, 2.1); ax.set_ylim(-0.1, 2.3)
    ax.set_title(f"Mask/Keep decision (test, calibrated thr {LAM})", fontsize=11)
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix_decision.png", dpi=140); plt.close()

    # ---------- markdown report ----------
    lines = ["# RF-DETR confusion matrix - current model (frozen test set)", "",
             f"Test pages: {len(test)} (human-labeled). Detection matrix @ raw conf >= {RAW}; "
             f"decision 2x2 @ calibrated threshold {LAM} (certified <=2% valid-answer-hidden).",
             "", "## A) Per-class detection matrix (rows=predicted, cols=actual)",
             "`background` column = false positives; `background` row = false negatives.", "",
             "| pred \\ actual | " + " | ".join(labels) + " |",
             "|" + "---|" * (NB + 2)]
    for i in range(NB + 1):
        lines.append(f"| **{labels[i]}** | " + " | ".join(str(cm[i, j]) for j in range(NB + 1)) + " |")
    lines += ["", "### Per-class TP / FP / FN / precision / recall", "",
              "| class | TP | FP | FN | precision | recall |", "|---|---|---|---|---|---|"]
    for c in range(NB):
        tp = int(cm[c, c]); fp = int(cm[c, :].sum() - tp); fn = int(cm[:, c].sum() - tp)
        pr = tp / (tp + fp) if (tp + fp) else float("nan")
        rc = tp / (tp + fn) if (tp + fn) else float("nan")
        lines.append(f"| {CLASSES[c]} | {tp} | {fp} | {fn} | {pr:.2f} | {rc:.2f} |")

    lines += ["", "## B) Business mask/keep 2x2 (matches the classic confusion-matrix diagram)", "",
              "| | should MASK (cancellation) | should KEEP (valid answer) |",
              "|---|---|---|",
              f"| **we MASKED** | TP = {TP} | **FP = {FP_valid}  (hid a real answer)** |",
              f"| **we KEPT** | FN = {FN}  (missed a scribble) | TN = {TN} |",
              "",
              f"- Also: **{FP_other}** mask boxes landed on neither a cancellation nor an answer (masking blank/other space).",
              f"- `overwritten`/`unclear` GT boxes (routed to human review, not in the 2x2): {review_gt}",
              "",
              "### Headline metrics",
              f"- **Valid-answer-hidden rate (THE safety number):** {valid_hidden*100:.2f}%  (FP / (FP+TN))",
              f"- **Mask recall (coverage of cancellations):** {mask_recall*100:.1f}%  (TP / (TP+FN))",
              f"- **Mask precision:** {mask_prec*100:.1f}%  (TP / (TP+FP+FP_other))",
              f"- **Specificity (answers correctly kept):** {specificity*100:.1f}%",
              "",
              "## How to read this (plain English)",
              "- **TP** = correctly hid a scribble. **FP** = wrongly hid a real answer (the dangerous mistake). "
              "**FN** = missed a scribble (mild). **TN** = correctly left a real answer alone.",
              "- A detector has no clean *True Negative* in framing A (infinite empty spots), which is why A omits TN "
              "and B counts TN at the answer-region level.",
              "- **To track better/worse:** re-run this on the SAME frozen test after each retrain and compare. "
              "Do NOT measure progress on the human-rectification stream (it is biased toward what the model flagged)."]
    (OUT / "confusion_matrix.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved -> {OUT}/confusion_matrix.md (+ _detection.png, _decision.png)")


if __name__ == "__main__":
    main()
