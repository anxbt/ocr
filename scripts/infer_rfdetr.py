"""Standalone RF-DETR cancellation-mask inference  (handoff / set-up-elsewhere).

Loads the trained weights + per-class calibrators + policy, runs on a folder of
images, and emits per-box decisions: mask / review / keep / ignore_low_conf.

Bundle this file with: checkpoint_best_ema.pth, calibrators.pkl, policy.json

Setup (the receiving intern):
  python -m venv .venv && source .venv/bin/activate          # python 3.11
  pip install "rfdetr==<PINNED_VERSION>" scikit-learn opencv-python pillow numpy
Run:
  python infer_rfdetr.py --images <folder> --out infer_out --render
Notes:
  - Needs torch (pulled by rfdetr). GPU recommended; CPU works but slow.
  - First run downloads the RF-DETR backbone weights (needs internet once).
  - The safe operating threshold is the calibrated 0.54 (<=2% valid-answer-hidden).
"""
import argparse
import glob
import json
import pickle
from pathlib import Path

CLASSES = ["crossed_out", "scribbled_out", "large_cut", "overwritten", "unclear", "valid_answer"]


def apply_cal(cal, cname, score):
    """Map a raw detector score to a calibrated probability using the fitted per-class calibrator."""
    method, m = cal.get(cname, ("identity", None))
    if method == "identity" or m is None:
        return float(score)
    if method == "isotonic":
        return float(m.predict([score])[0])
    return float(m.predict_proba([[score]])[0, 1])     # logistic / Platt


def decide(cname, calibrated, auto_mask, review, thr):
    if cname in auto_mask:
        return "mask" if calibrated >= thr else "ignore_low_conf"
    if cname in review:
        return "review"
    if cname == "valid_answer":
        return "keep"
    return "review"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="checkpoint_best_ema.pth")
    ap.add_argument("--calibrators", default="calibrators.pkl")
    ap.add_argument("--policy", default="policy.json")
    ap.add_argument("--images", required=True, help="folder of .jpg/.jpeg/.png")
    ap.add_argument("--out", default="infer_out")
    ap.add_argument("--threshold", type=float, default=0.54, help="calibrated mask threshold")
    ap.add_argument("--size", default="m", choices=["n", "s", "m"])
    ap.add_argument("--render", action="store_true", help="also write boxed images")
    a = ap.parse_args()

    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium
    from PIL import Image
    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[a.size]
    model = klass(pretrain_weights=a.weights)

    cal = pickle.load(open(a.calibrators, "rb"))
    pol = json.loads(Path(a.policy).read_text())
    auto_mask = set(pol.get("auto_mask_classes", ["crossed_out", "scribbled_out", "large_cut"]))
    review = set(pol.get("review_classes", ["overwritten", "unclear"]))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    paths = sorted(q for e in ("*.jpg", "*.jpeg", "*.png")
                   for q in glob.glob(str(Path(a.images) / e)))
    summary = []
    for p in paths:
        det = model.predict(Image.open(p).convert("RGB"), threshold=0.05)
        boxes = []
        for (x1, y1, x2, y2), cf, c in zip(det.xyxy, det.confidence, det.class_id):
            cname = CLASSES[int(c)] if int(c) < len(CLASSES) else str(int(c))
            calib = apply_cal(cal, cname, float(cf))
            boxes.append({"class": cname, "raw": round(float(cf), 4), "calibrated": round(calib, 4),
                          "box_xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                          "decision": decide(cname, calib, auto_mask, review, a.threshold)})
        (out / (Path(p).stem + ".json")).write_text(
            json.dumps({"image": Path(p).name, "boxes": boxes}, indent=2))
        if a.render:
            import cv2
            COL = {"mask": (0, 150, 0), "review": (0, 170, 230),
                   "keep": (140, 70, 20), "ignore_low_conf": (150, 150, 150)}
            im = cv2.imread(p)
            for b in boxes:
                x1, y1, x2, y2 = map(int, b["box_xyxy"]); col = COL.get(b["decision"], (0, 0, 220))
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
                cv2.putText(im, f"{b['class']} {b['calibrated']:.2f} {b['decision']}",
                            (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            cv2.imwrite(str(out / Path(p).name), im)
        summary.append({"image": Path(p).name,
                        "mask": sum(1 for b in boxes if b["decision"] == "mask"),
                        "review": sum(1 for b in boxes if b["decision"] == "review")})
    (out / "_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"processed {len(paths)} images -> {out}/  "
          f"(per-image JSON + _summary.json{' + renders' if a.render else ''})")


if __name__ == "__main__":
    main()
