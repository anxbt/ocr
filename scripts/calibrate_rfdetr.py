"""Hybrid calibration + RCPS thresholding for RF-DETR cancellation masking.

Consumes the local dump from modal_train.py::dump_for_calibration
(runs/calib/calib_dump_m_{val,test}.json) and does, on CPU:

  1. match predictions -> GT (one-to-one, per class, IoU>=0.5) -> TP/FP
  2. per-class calibration on AUTO-MASK classes only:
       crossed_out, scribbled_out -> isotonic ; large_cut -> logistic
       (overwritten, unclear -> NEVER auto-masked -> review -> not calibrated)
  3. reliability diagrams (before/after) per auto-mask class
  4. RCPS threshold on the CALIBRATED score using a HOEFFDING-BENTKUS upper
     confidence bound on the harm (tight when empirical harm ~ 0). Among safe
     lambdas pick the lowest -> MAX coverage. Reported across several target alphas.
  5. confirm on the frozen test split (realized harm + coverage).

Harm per page (conservative upper bound, [0,1]):
  sum over masked boxes of intersection-area with valid_answer GT / total valid_answer GT area.
"""
from __future__ import annotations
import json
import math
import pickle
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CLASSES = ["crossed_out", "scribbled_out", "large_cut", "overwritten", "unclear", "valid_answer"]
AUTO_MASK = {"crossed_out", "scribbled_out", "large_cut"}
CALIB_METHOD = {"crossed_out": "isotonic", "scribbled_out": "isotonic", "large_cut": "logistic"}
VALID_IDX = CLASSES.index("valid_answer")
DELTA, IOU = 0.05, 0.5
TARGET_ALPHAS = [0.01, 0.02, 0.03, 0.05]
DUMP_DIR = Path("runs/calib")


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def inter_area(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def load(split):
    return json.loads((DUMP_DIR / f"calib_dump_m_{split}.json").read_text())


def label_tp_fp(dump):
    per = {c: {"score": [], "tp": []} for c in CLASSES}
    for rec in dump.values():
        gts = rec["gt"]
        preds = sorted(rec["predictions"], key=lambda p: -p[1])
        taken = [False] * len(gts)
        for cls_i, score, *box in preds:
            if cls_i >= len(CLASSES):
                continue
            cname = CLASSES[cls_i]
            best, bi = IOU, -1
            for gi, g in enumerate(gts):
                if taken[gi] or g[0] != cls_i:
                    continue
                v = iou(box, g[1:])
                if v >= best:
                    best, bi = v, gi
            if bi >= 0:
                taken[bi] = True
            per[cname]["score"].append(score)
            per[cname]["tp"].append(1 if bi >= 0 else 0)
    return per


def fit_calibrators(per):
    cal = {}
    for c in AUTO_MASK:
        s = np.array(per[c]["score"]); y = np.array(per[c]["tp"])
        if len(s) < 5 or y.sum() == 0 or y.sum() == len(y):
            cal[c] = ("identity", None)
            continue
        if CALIB_METHOD[c] == "isotonic":
            m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
        else:
            m = LogisticRegression().fit(s.reshape(-1, 1), y)
        cal[c] = (CALIB_METHOD[c], m)
    return cal


def apply_cal(cal, cname, score):
    method, m = cal.get(cname, ("identity", None))
    if method == "identity":
        return float(score)
    if method == "isotonic":
        return float(m.predict([score])[0])
    return float(m.predict_proba([[score]])[0, 1])


def reliability(per, cal, outdir):
    bins = np.linspace(0, 1, 11)
    for c in AUTO_MASK:
        s = np.array(per[c]["score"]); y = np.array(per[c]["tp"])
        if len(s) < 5:
            continue
        cs = np.array([apply_cal(cal, c, x) for x in s])
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for arr, lab, col in [(s, "raw", "#C2703D"), (cs, "calibrated", "#2A4D6E")]:
            xs, ys = [], []
            for i in range(10):
                hi = arr <= bins[i+1] if i == 9 else arr < bins[i+1]
                m = (arr >= bins[i]) & hi
                if m.sum() >= 3:
                    xs.append(arr[m].mean()); ys.append(y[m].mean())
            ax.plot(xs, ys, "o-", color=col, label=lab, ms=4)
        ax.set_title(f"{c}  (n={len(s)}, TP={int(y.sum())})")
        ax.set_xlabel("confidence"); ax.set_ylabel("empirical precision")
        ax.legend(fontsize=8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        plt.tight_layout(); plt.savefig(outdir / f"reliability_{c}.png", dpi=130); plt.close()


def page_harm_coverage(dump, cal, lam):
    harms = []
    cov_hit = cov_tot = 0
    for rec in dump.values():
        gts = rec["gt"]
        valid = [g[1:] for g in gts if g[0] == VALID_IDX]
        valid_area = sum((b[2]-b[0])*(b[3]-b[1]) for b in valid)
        masked = []
        for cls_i, score, *box in rec["predictions"]:
            if cls_i < len(CLASSES) and CLASSES[cls_i] in AUTO_MASK and apply_cal(cal, CLASSES[cls_i], score) >= lam:
                masked.append((cls_i, box))
        if valid_area > 0:
            overlap = sum(inter_area(box, v) for _, box in masked for v in valid)
            harms.append(min(1.0, overlap / valid_area))
        else:
            harms.append(0.0)
        for g in gts:
            if g[0] < len(CLASSES) and CLASSES[g[0]] in AUTO_MASK:
                cov_tot += 1
                if any(ci == g[0] and iou(box, g[1:]) >= IOU for ci, box in masked):
                    cov_hit += 1
    return np.array(harms), (cov_hit / cov_tot if cov_tot else 0.0)


# ---- Hoeffding-Bentkus upper confidence bound on a [0,1] mean (the RCPS bound) ----
def _kl(a, b):
    a = min(max(a, 1e-9), 1 - 1e-9); b = min(max(b, 1e-9), 1 - 1e-9)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def _binom_cdf(k, n, p):
    k = int(math.floor(k))
    return sum(math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(0, k + 1))


def hb_pvalue(rhat, n, a):
    """p-value for H0: true risk >= a, given empirical rhat over n samples (Hoeffding-Bentkus)."""
    if a <= rhat:
        return 1.0
    hoeffding = math.exp(-n * _kl(rhat, a))
    bentkus = math.e * _binom_cdf(math.ceil(n * rhat), n, a)
    return min(1.0, hoeffding, bentkus)


def ucb_hb(rhat, n, delta):
    """(1-delta) upper confidence bound on the true risk = smallest a with p-value(a) <= delta."""
    if hb_pvalue(rhat, n, 1.0 - 1e-9) > delta:
        return 1.0
    lo, hi = rhat, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if hb_pvalue(rhat, n, mid) <= delta:
            hi = mid
        else:
            lo = mid
    return hi


def rcps_rows(dump, cal):
    n = len(dump)
    rows = []
    for lam in np.round(np.linspace(0.0, 1.0, 101), 3):
        harms, cov = page_harm_coverage(dump, cal, lam)
        rhat = float(harms.mean())
        rows.append((float(lam), rhat, ucb_hb(rhat, n, DELTA), cov))
    return rows


def safe_lambda(rows, alpha):
    """smallest lambda (=> max coverage) whose UCB and all larger lambdas' UCB <= alpha."""
    for i, r in enumerate(rows):
        if all(rr[2] <= alpha for rr in rows[i:]):
            return r
    return None


def main():
    DUMP_DIR.mkdir(parents=True, exist_ok=True)
    val, test = load("val"), load("test")
    per = label_tp_fp(val)
    cal = fit_calibrators(per)
    reliability(per, cal, DUMP_DIR)
    rows = rcps_rows(val, cal)
    n = len(val)

    g = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4)); fig.patch.set_facecolor("#FBF7EF")
    ax.plot(g, [r[2] for r in rows], label="harm UCB (Bentkus, val)", color="#C2703D")
    ax.plot(g, [r[3] for r in rows], label="coverage (val)", color="#2A4D6E")
    ax.plot(g, [r[1] for r in rows], label="harm empirical (val)", color="#9A9385", lw=1, ls=":")
    for a in TARGET_ALPHAS:
        ax.axhline(a, color="k", lw=0.5, ls="--", alpha=0.4)
    ax.set_xlabel("calibrated-score threshold"); ax.set_ylabel("rate")
    ax.legend(fontsize=8); ax.set_title("Harm UCB (Bentkus) vs Coverage")
    plt.tight_layout(); plt.savefig(DUMP_DIR / "harm_coverage_curve.png", dpi=130); plt.close()

    rep = ["# RF-DETR calibration + RCPS (Hoeffding-Bentkus)", "",
           f"delta={DELTA} (1-conf), IoU={IOU}, val pages (n)={n}", "",
           "## Per-class (val)"]
    for c in CLASSES:
        nn = len(per[c]["score"]); tp = int(sum(per[c]["tp"])) if nn else 0
        tag = ("AUTO-MASK/" + CALIB_METHOD.get(c, "-")) if c in AUTO_MASK else (
            "REVIEW (not calibrated)" if c in ("overwritten", "unclear") else "keep/veto")
        rep.append(f"- {c}: n_pred={nn}, TP={tp}  [{tag}]")

    rep += ["", "## Certifiable operating points (Bentkus UCB <= target alpha, 95% conf)",
            "| target alpha | certifiable? | lambda | val coverage | test harm (emp) | test coverage |",
            "|---|---|---|---|---|---|"]
    best = None
    for a in TARGET_ALPHAS:
        s = safe_lambda(rows, a)
        if s and s[3] > 0:
            th, tc = page_harm_coverage(test, cal, s[0])
            rep.append(f"| {a} | YES | {s[0]} | {s[3]:.3f} | {float(th.mean()):.4f} | {tc:.3f} |")
            if best is None:
                best = (a, s[0], s[3])
        elif s:
            rep.append(f"| {a} | only trivial (coverage 0) | {s[0]} | 0.000 | - | - |")
        else:
            rep.append(f"| {a} | NO | - | - | - | - |")

    tightest = min(r[2] for r in rows)
    rep += ["", "## Summary",
            f"- Tightest certifiable harm bound (any lambda) = {tightest:.4f} (~{tightest*100:.1f}%).",
            (f"- Smallest USEFUL guarantee: alpha={best[0]} at lambda={best[1]} -> provably <= "
             f"{best[0]*100:.0f}% valid-answer-hidden with {best[2]*100:.0f}% coverage." if best
             else "- No useful (coverage>0) certifiable operating point even at the loosest target alpha."),
            "- Empirical harm is ~0 at high thresholds; Bentkus exploits that, unlike Hoeffding (slack alone was ~10%).",
            "- Coverage ceiling is the detector's recall - calibration cannot add coverage the model lacks."]

    (DUMP_DIR / "policy.json").write_text(json.dumps({
        "auto_mask_classes": sorted(AUTO_MASK), "review_classes": ["overwritten", "unclear"],
        "calibration_method": CALIB_METHOD, "delta": DELTA, "iou": IOU, "bound": "hoeffding-bentkus",
        "certifiable": {str(a): (safe_lambda(rows, a)[0]
                                 if (safe_lambda(rows, a) and safe_lambda(rows, a)[3] > 0) else None)
                        for a in TARGET_ALPHAS},
        "tightest_certifiable_harm": round(tightest, 4)}, indent=2))
    with open(DUMP_DIR / "calibrators.pkl", "wb") as f:
        pickle.dump(cal, f)
    (DUMP_DIR / "report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nsaved -> {DUMP_DIR}/")


if __name__ == "__main__":
    main()
