"""Modal wrapper: train YOLO26 (n/s/m) + RF-DETR (n/s/m) in PARALLEL on cloud GPUs.

This is the real parallelism for the spec's Phase 2: each model trains in its own
GPU container at the same time (not on your Mac, which has one GPU and no CUDA).

One-time setup (on your laptop):
    pip install modal
    modal token new                       # browser auth
    modal volume create exam-detector-vol
    modal volume put exam-detector-vol data/yolo_manual /yolo_manual

Launch everything in parallel:
    modal run scripts/modal_train.py
Launch a subset / tune:
    modal run scripts/modal_train.py --models yolo:n,rfdetr:n --epochs 50 --imgsz 1024

Collect results:
    modal volume get exam-detector-vol /runs ./runs/modal      # weights + plots + metrics
    # plus runs/modal_summary.json is written locally with the comparison table

Organized output layout (on the Volume, under /runs):
    /runs/yolo/yolo26{n,s,m}/        ultralytics run dir (weights/, results.csv, plots)
    /runs/yolo/yolo26{n,s,m}_test/   metrics on the FROZEN test split
    /runs/rfdetr/rfdetr_{n,s,m}/     rf-detr output_dir (checkpoints + metrics)
    runs/modal_summary.json          every model's test mAP in one file (written locally)
"""
from __future__ import annotations

import json

import modal

app = modal.App("exam-detector")
vol = modal.Volume.from_name("exam-detector-vol", create_if_missing=True)

VOL_PATH = "/vol"
DATA_YOLO = f"{VOL_PATH}/yolo_manual"      # uploaded by `modal volume put`
DATA_COCO = f"{VOL_PATH}/coco_manual"      # derived from DATA_YOLO (for RF-DETR)
RUNS = f"{VOL_PATH}/runs"
GPU = "L4"                                  # 24GB, ~$0.80/hr (spec §7)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "ultralytics",            # YOLO26
        "rfdetr[train,loggers]",  # RF-DETR (Roboflow, Apache-2.0) — [train] pulls pytorch_lightning
        "pycocotools",
        "opencv-python-headless",
    )
)

CLASSES = ["crossed_out", "scribbled_out", "large_cut", "overwritten", "unclear", "valid_answer"]


def _modal_data_yaml() -> str:
    """Write a data.yaml whose `path` points at the Volume location, return its path."""
    from pathlib import Path
    p = Path(DATA_YOLO) / "data.modal.yaml"
    p.write_text(
        f"path: {DATA_YOLO}\n"
        "train: images/train\nval: images/val\ntest: images/test\n\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )
    return str(p)


# ----------------------------------------------------------------------------- YOLO26
@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=8 * 3600)
def train_yolo(size: str, epochs: int, imgsz: int) -> dict:
    import os
    # mlflow gets pulled in transitively (via rfdetr[loggers]); ultralytics then auto-logs to it
    # and crashes on mlflow's maintenance-mode file backend. We log to the Volume, so disable it.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    from ultralytics import settings as ul_settings
    try:
        ul_settings.update({"mlflow": False})
    except Exception:
        pass
    from ultralytics import YOLO

    data_yaml = _modal_data_yaml()
    name = f"yolo26{size}"
    used = name
    try:
        model = YOLO(f"{name}.pt")            # YOLO26 weights
    except Exception:
        used = f"yolo11{size}"                # fallback if this ultralytics lacks YOLO26
        model = YOLO(f"{used}.pt")

    batch = 8 if imgsz > 1024 else -1   # cap batch at high res; auto-batch overshot and OOM'd at 1280
    model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, device=0,
                project=f"{RUNS}/yolo", name=name, exist_ok=True, plots=True)

    def _eval(split):
        r = model.val(data=data_yaml, split=split, device=0,
                      project=f"{RUNS}/yolo", name=f"{name}_{split}", exist_ok=True, plots=True)
        pc = {}
        try:
            for i, c in enumerate(CLASSES):
                pc[c] = round(float(r.box.maps[i]), 4)   # mAP50-95 per class
        except Exception:
            pass
        return round(float(r.box.map50), 4), round(float(r.box.map), 4), pc

    v50, v, vpc = _eval("val")
    t50, t, _ = _eval("test")
    vol.commit()
    return {"family": "yolo", "model": name, "weights_as": used,
            "val_map50": v50, "val_map": v, "val_per_class": vpc,
            "test_map50": t50, "test_map": t}


# ----------------------------------------------------------------------------- RF-DETR
def _build_coco_on_volume():
    """Derive a COCO dataset (train/valid/test) from the YOLO split already on the Volume,
    so RF-DETR trains on the EXACT same frozen split as YOLO (fair comparison)."""
    import shutil
    from pathlib import Path
    import cv2

    src = Path(DATA_YOLO)
    dst = Path(DATA_COCO)
    if (dst / "test" / "_annotations.coco.json").exists():
        return str(dst)

    # COCO categories are 1-indexed; supercategory kept simple.
    categories = [{"id": i + 1, "name": c, "supercategory": "region"} for i, c in enumerate(CLASSES)]
    split_map = {"train": "train", "val": "valid", "test": "test"}  # RF-DETR wants 'valid'

    for ysp, csp in split_map.items():
        out_dir = dst / csp
        out_dir.mkdir(parents=True, exist_ok=True)
        images, annotations = [], []
        img_id, ann_id = 0, 0
        img_dir = src / "images" / ysp
        lbl_dir = src / "labels" / ysp
        for img_p in sorted(img_dir.glob("*.jpg")):
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            H, W = im.shape[:2]
            img_id += 1
            fn = img_p.name
            if not (out_dir / fn).exists():
                shutil.copy2(str(img_p), str(out_dir / fn))  # Modal volume rejects hardlinks
            images.append({"id": img_id, "file_name": fn, "width": W, "height": H})
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if lbl_p.exists():
                for line in lbl_p.read_text().splitlines():
                    if not line.strip():
                        continue
                    cid, cx, cy, w, h = line.split()
                    cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                    x, y = cx - w / 2, cy - h / 2
                    ann_id += 1
                    annotations.append({"id": ann_id, "image_id": img_id,
                                        "category_id": int(cid) + 1,
                                        "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                                        "area": round(w * h, 2), "iscrowd": 0})
        (out_dir / "_annotations.coco.json").write_text(json.dumps(
            {"images": images, "annotations": annotations, "categories": categories}))
    vol.commit()
    return str(dst)


@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=12 * 3600)
def train_rfdetr(size: str, epochs: int, resolution: int = None) -> dict:
    coco_dir = _build_coco_on_volume()
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium
    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[size]
    out = f"{RUNS}/rfdetr/rfdetr_{size}"

    # higher resolution costs memory; shrink batch + raise grad-accum to keep effective batch ~16
    bs, ga = (2, 8) if (resolution and resolution > 640) else (4, 4)
    kw = dict(dataset_dir=coco_dir, epochs=epochs, batch_size=bs,
              grad_accum_steps=ga, output_dir=out)
    if resolution:
        kw["resolution"] = resolution   # must be divisible by 56 (e.g. 784 = 56*14)
    model = klass()
    model.train(**kw)
    vol.commit()

    # rf-detr writes per-epoch val metrics to metrics.csv; take the best-mAP epoch.
    val_map50 = val_map = None
    val_per_class = {}
    try:
        import csv as _csv
        from pathlib import Path
        rows = [r for r in _csv.DictReader((Path(out) / "metrics.csv").open())
                if r.get("val/mAP_50_95") not in (None, "", "nan")]
        best = max(rows, key=lambda r: float(r["val/mAP_50_95"]))
        val_map50 = round(float(best["val/mAP_50"]), 4)
        val_map = round(float(best["val/mAP_50_95"]), 4)
        for c in CLASSES:
            k = f"val/AP/{c}"
            if best.get(k) not in (None, "", "nan"):
                val_per_class[c] = round(float(best[k]), 4)
    except Exception as e:
        val_per_class = {"_parse_error": str(e)}
    return {"family": "rfdetr", "model": f"rfdetr_{size}", "output_dir": out,
            "val_map50": val_map50, "val_map": val_map, "val_per_class": val_per_class}


@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=12 * 3600)
def train_rfdetr_lossvariant(size: str = "m", epochs: int = 150, resolution: int = 768,
                             varifocal: bool = True, set_cost_class: float = 0.0,
                             focal_alpha: float = 0.0, tag: str = "lossvar") -> dict:
    """Cheap focal-FAMILY experiment (kwargs only, NO fork): retrain RF-DETR with loss-side
    levers (use_varifocal_loss / set_cost_class / focal_alpha) to test if rare-class recall
    improves vs the baseline. Writes a SEPARATE output_dir so the baseline stays intact."""
    coco_dir = _build_coco_on_volume()
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium
    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[size]
    out = f"{RUNS}/rfdetr/rfdetr_{size}_{tag}"
    bs, ga = (2, 8) if (resolution and resolution > 640) else (4, 4)
    kw = dict(dataset_dir=coco_dir, epochs=epochs, batch_size=bs, grad_accum_steps=ga,
              output_dir=out, resolution=resolution)
    if varifocal:
        kw["use_varifocal_loss"] = True
    if set_cost_class and set_cost_class > 0:
        kw["set_cost_class"] = set_cost_class
    if focal_alpha and focal_alpha > 0:
        kw["focal_alpha"] = focal_alpha
    print("LOSS-VARIANT kwargs:", {k: v for k, v in kw.items() if k != "dataset_dir"})
    model = klass()
    model.train(**kw)
    vol.commit()

    # CONFIRM the loss kwargs actually took effect (train is (self,**kwargs) -> a bad name is silently ignored)
    def _find(obj, names, seen=None, depth=0):
        seen = seen or set()
        if id(obj) in seen or depth > 4:
            return {}
        seen.add(id(obj))
        found = {n: getattr(obj, n) for n in names if hasattr(obj, n)}
        for attr in ("model", "criterion", "matcher", "module"):
            if hasattr(obj, attr):
                try:
                    found.update(_find(getattr(obj, attr), names, seen, depth + 1))
                except Exception:
                    pass
        return found
    try:
        conf = _find(model, ["use_varifocal_loss", "focal_alpha", "cost_class", "set_cost_class"])
        conf = {k: (float(v) if isinstance(v, (int, float)) else bool(v)) for k, v in conf.items()}
        print("CONFIRM applied loss config:", conf)
    except Exception as e:
        conf = {"_introspect_error": str(e)}

    val_map50 = val_map = None
    val_per_class = {}
    try:
        import csv as _csv
        from pathlib import Path
        rows = [r for r in _csv.DictReader((Path(out) / "metrics.csv").open())
                if r.get("val/mAP_50_95") not in (None, "", "nan")]
        best = max(rows, key=lambda r: float(r["val/mAP_50_95"]))
        val_map50 = round(float(best["val/mAP_50"]), 4)
        val_map = round(float(best["val/mAP_50_95"]), 4)
        for c in CLASSES:
            k = f"val/AP/{c}"
            if best.get(k) not in (None, "", "nan"):
                val_per_class[c] = round(float(best[k]), 4)
    except Exception as e:
        val_per_class = {"_parse_error": str(e)}
    return {"family": "rfdetr", "model": f"rfdetr_{size}_{tag}", "output_dir": out,
            "applied_loss_config": conf, "val_map50": val_map50, "val_map": val_map,
            "val_per_class": val_per_class}


# ----------------------------------------------------------------------------- visualize
@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=1800)
def predict_rfdetr(size: str = "m", split: str = "val", n: int = 12, threshold: float = 0.4) -> dict:
    """Load a trained RF-DETR checkpoint and render its predictions on N held-out images,
    so we can eyeball qualitative quality (RF-DETR doesn't auto-save prediction images)."""
    import glob
    from pathlib import Path
    import cv2
    from PIL import Image
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium

    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[size]
    ckpt = f"{RUNS}/rfdetr/rfdetr_{size}/checkpoint_best_ema.pth"
    model = klass(pretrain_weights=ckpt)
    names = {i + 1: c for i, c in enumerate(CLASSES)}      # COCO ids were 1-indexed
    names.update({i: c for i, c in enumerate(CLASSES)})    # also handle 0-indexed, just in case

    out_dir = Path(f"{RUNS}/rfdetr/rfdetr_{size}_{split}_preds")
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(glob.glob(f"{DATA_YOLO}/images/{split}/*.jpg"))[:n]
    rendered = 0
    for p in imgs:
        det = model.predict(Image.open(p).convert("RGB"), threshold=threshold)
        im = cv2.imread(p)
        for (x1, y1, x2, y2), conf, cid in zip(det.xyxy, det.confidence, det.class_id):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(im, f"{names.get(int(cid), int(cid))} {conf:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / Path(p).name), im)
        rendered += 1
    vol.commit()
    return {"size": size, "rendered": rendered, "dir": str(out_dir), "threshold": threshold}


@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=1800)
def predict_yolo(size: str = "m", split: str = "test", n: int = 12, conf: float = 0.25) -> dict:
    """Render a trained YOLO model's predictions on N held-out images (never trained on)."""
    import os, glob
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    from ultralytics import settings as ul_settings
    try:
        ul_settings.update({"mlflow": False})
    except Exception:
        pass
    from ultralytics import YOLO

    weights = f"{RUNS}/yolo/yolo26{size}/weights/best.pt"
    model = YOLO(weights)
    imgs = sorted(glob.glob(f"{DATA_YOLO}/images/{split}/*.jpg"))[:n]
    out = f"{RUNS}/yolo/yolo26{size}_{split}_preds"
    model.predict(imgs, conf=conf, save=True, project=out, name="render", exist_ok=True, line_width=2)
    vol.commit()
    return {"weights": weights, "split": split, "rendered": len(imgs), "dir": f"{out}/render"}


@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=2400)
def eval_rfdetr(size: str = "m", degrade: bool = False) -> dict:
    """Evaluate RF-DETR on the FULL frozen test set vs COCO ground truth.
    Class-agnostic detection metrics at IoU>=0.5: precision, recall, miss-rate, FP/image.
    degrade=True simulates a phone->S3 upload: downscale longest side to 800px + JPEG quality 35."""
    import json, glob, io
    from pathlib import Path
    from PIL import Image
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium

    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[size]
    model = klass(pretrain_weights=f"{RUNS}/rfdetr/rfdetr_{size}/checkpoint_best_ema.pth")

    coco = json.loads(Path(f"{DATA_COCO}/test/_annotations.coco.json").read_text())
    id2name = {im["id"]: im["file_name"] for im in coco["images"]}
    gt = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gt.setdefault(id2name[a["image_id"]], []).append([x, y, x + w, y + h])

    def iou(a, b):
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / ua if ua > 0 else 0

    files = sorted(glob.glob(f"{DATA_COCO}/test/*.jpg"))
    preds = {}
    for p in files:
        pil = Image.open(p).convert("RGB"); sx = sy = 1.0
        if degrade:
            w0, h0 = pil.size; s = 800 / max(w0, h0)
            if s < 1: pil = pil.resize((int(w0*s), int(h0*s)))
            buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=35); buf.seek(0)
            pil = Image.open(buf).convert("RGB")
            sx, sy = w0 / pil.size[0], h0 / pil.size[1]   # map preds back to original-res GT
        det = model.predict(pil, threshold=0.05)
        preds[Path(p).name] = [[float(x1)*sx, float(y1)*sy, float(x2)*sx, float(y2)*sy, float(c)]
                               for (x1, y1, x2, y2), c in zip(det.xyxy, det.confidence)]

    n_img = len(files); n_gt = sum(len(v) for v in gt.values())
    by_conf = {}
    for conf in (0.25, 0.40):
        TP = FP = FN = 0
        for p in files:
            fn = Path(p).name
            gboxes = gt.get(fn, []); matched = [False] * len(gboxes)
            for b in sorted((b for b in preds[fn] if b[4] >= conf), key=lambda b: -b[4]):
                best, bi = 0.5, -1
                for i, g in enumerate(gboxes):
                    if not matched[i] and iou(b[:4], g) >= best:
                        best, bi = iou(b[:4], g), i
                if bi >= 0: matched[bi] = True; TP += 1
                else: FP += 1
            FN += matched.count(False)
        prec = TP/(TP+FP) if TP+FP else 0.0
        rec = TP/(TP+FN) if TP+FN else 0.0
        by_conf[f"conf_{conf}"] = {"precision": round(prec, 3), "recall": round(rec, 3),
                                   "miss_rate": round(1-rec, 3), "fp_per_image": round(FP/n_img, 2),
                                   "TP": TP, "FP": FP, "FN": FN}
    result = {"model": f"rfdetr_{size}", "degraded": degrade, "n_images": n_img,
              "n_gt_boxes": n_gt, "iou_threshold": 0.5, "by_conf": by_conf}
    outp = Path(f"{RUNS}/eval"); outp.mkdir(parents=True, exist_ok=True)
    (outp / f"rfdetr_{size}_{'degraded' if degrade else 'clean'}.json").write_text(json.dumps(result, indent=2))
    vol.commit()
    return result


@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=2400)
def eval_rfdetr_detailed(size: str = "m", conf: float = 0.25) -> dict:
    """Class-aware test-set eval: per-class recall/miss + a manifest of every missed GT box
    + rendered pages (missed GT boxes in RED, detected in GREEN)."""
    import json, glob
    from collections import Counter
    from pathlib import Path
    import cv2
    from PIL import Image
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium

    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[size]
    model = klass(pretrain_weights=f"{RUNS}/rfdetr/rfdetr_{size}/checkpoint_best_ema.pth")
    CLS = CLASSES

    coco = json.loads(Path(f"{DATA_COCO}/test/_annotations.coco.json").read_text())
    id2name = {im["id"]: im["file_name"] for im in coco["images"]}
    gt = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gt.setdefault(id2name[a["image_id"]], []).append((a["category_id"], [x, y, x + w, y + h]))

    def iou(a, b):
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / ua if ua > 0 else 0

    files = sorted(glob.glob(f"{DATA_COCO}/test/*.jpg"))
    preds = {}
    for p in files:
        det = model.predict(Image.open(p).convert("RGB"), threshold=conf)
        preds[Path(p).name] = [(int(c), [float(x1), float(y1), float(x2), float(y2)], float(cf))
                               for (x1, y1, x2, y2), cf, c in zip(det.xyxy, det.confidence, det.class_id)]

    # resolve pred-class-id vs GT category_id offset via class-agnostic matches (vote)
    off = Counter()
    for fn, gl in gt.items():
        pl = preds.get(fn, []); used = [False] * len(pl)
        for catid, gb in gl:
            best, bi = 0.5, -1
            for i, (pc, pb, pcf) in enumerate(pl):
                if not used[i] and iou(gb, pb) >= best: best, bi = iou(gb, pb), i
            if bi >= 0:
                used[bi] = True; off[catid - preds[fn][bi][0]] += 1
    offset = off.most_common(1)[0][0] if off else 1
    gidx = lambda catid: catid - 1
    pidx = lambda pc: pc + offset - 1

    per = {c: {"gt": 0, "hit": 0} for c in CLS}
    misses = []; detail = {}
    for p in files:
        fn = Path(p).name; gl = gt.get(fn, []); pl = preds.get(fn, []); usedp = [False] * len(pl)
        matched, missed = [], []
        for catid, gb in gl:
            gi = gidx(catid)
            if 0 <= gi < len(CLS): per[CLS[gi]]["gt"] += 1
            best, bi = 0.5, -1
            for i, (pc, pb, pcf) in enumerate(pl):
                if usedp[i] or pidx(pc) != gi: continue
                if iou(gb, pb) >= best: best, bi = iou(gb, pb), i
            if bi >= 0:
                usedp[bi] = True
                if 0 <= gi < len(CLS): per[CLS[gi]]["hit"] += 1
                matched.append(gb)
            else:
                cls = CLS[gi] if 0 <= gi < len(CLS) else str(catid)
                missed.append((cls, gb)); misses.append({"image": fn, "class": cls, "box": [round(v, 1) for v in gb]})
        detail[fn] = {"matched": matched, "missed": missed}

    table = {c: {"gt": v["gt"], "detected": v["hit"],
                 "recall": round(v["hit"]/v["gt"], 3) if v["gt"] else None,
                 "miss_rate": round(1 - v["hit"]/v["gt"], 3) if v["gt"] else None} for c, v in per.items()}

    outdir = Path(f"{RUNS}/eval/rfdetr_{size}_misses"); outdir.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for fn, d in sorted(detail.items(), key=lambda kv: -len(kv[1]["missed"])):
        if not d["missed"] or rendered >= 18: break
        im = cv2.imread(f"{DATA_COCO}/test/{fn}")
        if im is None: continue
        for gb in d["matched"]:
            x1, y1, x2, y2 = map(int, gb); cv2.rectangle(im, (x1, y1), (x2, y2), (0, 180, 0), 3)
        for cls, gb in d["missed"]:
            x1, y1, x2, y2 = map(int, gb); cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(im, f"MISS:{cls}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(outdir / fn), im); rendered += 1

    result = {"model": f"rfdetr_{size}", "conf": conf, "class_id_offset_used": offset,
              "per_class": table, "total_missed_boxes": len(misses), "rendered_miss_images": rendered}
    ep = Path(f"{RUNS}/eval"); ep.mkdir(parents=True, exist_ok=True)
    (ep / f"rfdetr_{size}_perclass.json").write_text(json.dumps(result, indent=2))
    (ep / f"rfdetr_{size}_misses.json").write_text(json.dumps(misses, indent=2))
    vol.commit()
    return result


@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=2400)
def compare_render(size: str = "m", n: int = 6, conf: float = 0.25) -> dict:
    """3-panel side-by-side per test page: [hand-label GT] | [model on clean] | [model on compressed]."""
    import json, glob, io
    from pathlib import Path
    import cv2
    import numpy as np
    from PIL import Image
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium

    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[size]
    model = klass(pretrain_weights=f"{RUNS}/rfdetr/rfdetr_{size}/checkpoint_best_ema.pth")
    CLS = CLASSES
    PAL = {"crossed_out": (0, 0, 220), "scribbled_out": (220, 120, 0), "large_cut": (0, 180, 0),
           "overwritten": (0, 170, 220), "unclear": (180, 0, 180), "valid_answer": (0, 120, 0)}

    coco = json.loads(Path(f"{DATA_COCO}/test/_annotations.coco.json").read_text())
    id2name = {im["id"]: im["file_name"] for im in coco["images"]}
    gt = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gt.setdefault(id2name[a["image_id"]], []).append((a["category_id"], [x, y, x + w, y + h]))
    chosen = [fn for fn, _ in sorted(gt.items(), key=lambda kv: -len(kv[1]))[:n]]

    def cname(i): return CLS[i] if 0 <= i < len(CLS) else str(i)

    def draw(img, boxes, title):
        im = img.copy()
        for cls, (x1, y1, x2, y2), lab in boxes:
            c = PAL.get(cls, (0, 0, 255))
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), c, 3)
            cv2.putText(im, lab, (int(x1), max(16, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)
        bn = np.full((54, im.shape[1], 3), 245, np.uint8)
        cv2.putText(bn, title, (12, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 40), 2, cv2.LINE_AA)
        return cv2.vconcat([bn, im])

    def pred_boxes(det):
        return [(cname(int(c)), [float(x1), float(y1), float(x2), float(y2)], f"{cname(int(c))} {cf:.2f}")
                for (x1, y1, x2, y2), cf, c in zip(det.xyxy, det.confidence, det.class_id)]

    outdir = Path(f"{RUNS}/eval/rfdetr_{size}_compare"); outdir.mkdir(parents=True, exist_ok=True)
    H = 1100
    for fn in chosen:
        orig = cv2.imread(f"{DATA_COCO}/test/{fn}")
        if orig is None: continue
        gboxes = [(cname(catid - 1), b, cname(catid - 1)) for catid, b in gt[fn]]
        pA = draw(orig, gboxes, "Hand labels (truth)")
        pB = draw(orig, pred_boxes(model.predict(Image.open(f"{DATA_COCO}/test/{fn}").convert("RGB"), threshold=conf)),
                  "Model - clean")
        pil = Image.open(f"{DATA_COCO}/test/{fn}").convert("RGB"); w0, h0 = pil.size
        s = 800 / max(w0, h0); pil2 = pil.resize((int(w0*s), int(h0*s))) if s < 1 else pil
        buf = io.BytesIO(); pil2.save(buf, format="JPEG", quality=35); buf.seek(0); pil2 = Image.open(buf).convert("RGB")
        cimg = cv2.cvtColor(np.array(pil2), cv2.COLOR_RGB2BGR)
        pC = draw(cimg, pred_boxes(model.predict(pil2, threshold=conf)), "Model - compressed 800px q35")
        rs = lambda p: cv2.resize(p, (int(p.shape[1] * H / p.shape[0]), H))
        cv2.imwrite(str(outdir / fn), cv2.hconcat([rs(pA), rs(pB), rs(pC)]))
    vol.commit()
    return {"rendered": len(chosen), "dir": str(outdir), "images": chosen}


@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=1800)
def predict_folder(subdir: str, size: str = "m", threshold: float = 0.25) -> dict:
    """Render RF-DETR predictions on every jpg in VOL/<subdir> (arbitrary images, no ground truth)."""
    import glob
    from pathlib import Path
    import cv2
    from PIL import Image
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium

    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[size]
    model = klass(pretrain_weights=f"{RUNS}/rfdetr/rfdetr_{size}/checkpoint_best_ema.pth")
    names = {i: c for i, c in enumerate(CLASSES)}   # preds are 0-indexed (offset confirmed)
    PAL = {"crossed_out": (0, 0, 220), "scribbled_out": (220, 120, 0), "large_cut": (0, 180, 0),
           "overwritten": (0, 170, 220), "unclear": (180, 0, 180), "valid_answer": (0, 120, 0)}
    out = Path(f"{VOL_PATH}/{subdir}_preds"); out.mkdir(parents=True, exist_ok=True)
    n = 0; total_boxes = 0
    for p in sorted(glob.glob(f"{VOL_PATH}/{subdir}/*.jpg")):
        det = model.predict(Image.open(p).convert("RGB"), threshold=threshold)
        im = cv2.imread(p)
        for (x1, y1, x2, y2), cf, c in zip(det.xyxy, det.confidence, det.class_id):
            cls = names.get(int(c), str(int(c))); col = PAL.get(cls, (0, 0, 220))
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(im, f"{cls} {cf:.2f}", (int(x1), max(14, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            total_boxes += 1
        cv2.imwrite(str(out / Path(p).name), im); n += 1
    vol.commit()
    return {"rendered": n, "total_boxes": total_boxes, "dir": str(out)}


@app.function(image=image, gpu=GPU, volumes={VOL_PATH: vol}, timeout=2400)
def dump_for_calibration(size: str = "m", split: str = "val") -> dict:
    """Dump raw RF-DETR predictions (low threshold 0.05) + GT per image for LOCAL calibration/thresholding.
    All matching/calibration/RCPS happens locally on this dump (no repeated GPU)."""
    import json, glob
    from pathlib import Path
    from PIL import Image
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium

    klass = {"n": RFDETRNano, "s": RFDETRSmall, "m": RFDETRMedium}[size]
    model = klass(pretrain_weights=f"{RUNS}/rfdetr/rfdetr_{size}/checkpoint_best_ema.pth")
    coco = json.loads(Path(f"{DATA_COCO}/{split}/_annotations.coco.json").read_text())
    id2name = {im["id"]: im["file_name"] for im in coco["images"]}
    dims = {im["file_name"]: [im["width"], im["height"]] for im in coco["images"]}
    gt = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gt.setdefault(id2name[a["image_id"]], []).append([a["category_id"] - 1, x, y, x + w, y + h])

    out = {}
    for p in sorted(glob.glob(f"{DATA_COCO}/{split}/*.jpg")):
        fn = Path(p).name
        det = model.predict(Image.open(p).convert("RGB"), threshold=0.05)
        preds = [[int(c), round(float(cf), 5), round(float(x1), 1), round(float(y1), 1),
                  round(float(x2), 1), round(float(y2), 1)]
                 for (x1, y1, x2, y2), cf, c in zip(det.xyxy, det.confidence, det.class_id)]
        w, h = dims.get(fn, [None, None])
        out[fn] = {"width": w, "height": h, "predictions": preds, "gt": gt.get(fn, [])}
    ep = Path(f"{RUNS}/eval"); ep.mkdir(parents=True, exist_ok=True)
    (ep / f"calib_dump_{size}_{split}.json").write_text(json.dumps(out))
    vol.commit()
    return {"split": split, "images": len(out),
            "predictions": sum(len(v["predictions"]) for v in out.values()),
            "gt_boxes": sum(len(v["gt"]) for v in out.values())}


@app.function(image=image, timeout=900)
def inspect_rfdetr() -> dict:
    """Read-only: introspect the installed rfdetr to see if it exposes a custom sampler +
    matcher/loss config, and what its default classification loss (focal? alpha/gamma) is."""
    import rfdetr, inspect, importlib, pkgutil, re
    print("rfdetr version:", getattr(rfdetr, "__version__", "?"))
    from rfdetr import RFDETRMedium
    for meth in ["__init__", "train"]:
        try:
            print(f"\n=== RFDETRMedium.{meth} signature ===")
            print(inspect.signature(getattr(RFDETRMedium, meth)))
        except Exception as e:
            print(f"  {meth}: {e}")
    KEYS = ["focal", "varifocal", "sigmoid_focal", "alpha", "gamma", "repeatfactor",
            "repeat_factor", "sampler", "weightedrandom", "cost_class", "class_weight",
            "num_workers", "shuffle", "DataLoader"]
    print("\n=== keyword scan across rfdetr submodules ===")
    for mod in pkgutil.walk_packages(rfdetr.__path__, rfdetr.__name__ + "."):
        nm = mod.name
        if not any(k in nm.lower() for k in ["match", "criter", "loss", "sampl", "dataset",
                                             "data", "train", "engine", "build", "detr"]):
            continue
        try:
            src = inspect.getsource(importlib.import_module(nm))
        except Exception:
            continue
        hits = [(i + 1, ln.strip()) for i, ln in enumerate(src.splitlines())
                if any(re.search(k, ln, re.I) for k in KEYS)]
        if hits:
            print(f"\n--- {nm} ({len(hits)} hits) ---")
            for ln_no, ln in hits[:22]:
                print(f"  {ln_no}: {ln[:160]}")
    return {"ok": True}


# ----------------------------------------------------------------------------- launcher
@app.local_entrypoint()
def main(models: str = "yolo:n,yolo:s,yolo:m,rfdetr:n,rfdetr:s,rfdetr:m",
         epochs: int = 100, imgsz: int = 1024):
    """Spawn every requested model in parallel (one GPU container each), then collect."""
    jobs = []
    for spec in [s.strip() for s in models.split(",") if s.strip()]:
        parts = spec.split(":")
        fam, size = parts[0], parts[1]
        res = int(parts[2]) if len(parts) > 2 else None   # optional per-model resolution
        if fam == "yolo":
            jobs.append((spec, train_yolo.spawn(size, epochs, res or imgsz)))
        elif fam == "rfdetr":
            jobs.append((spec, train_rfdetr.spawn(size, epochs, res)))
        else:
            print(f"  [skip] unknown family in '{spec}'")
    print(f"launched {len(jobs)} parallel jobs: {[s for s, _ in jobs]}")

    results = []
    for spec, call in jobs:
        try:
            results.append(call.get())
        except Exception as e:
            results.append({"model": spec, "error": str(e)})

    import pathlib
    out = pathlib.Path("runs"); out.mkdir(exist_ok=True)
    (out / "modal_summary.json").write_text(json.dumps(results, indent=2))
    print("\n=== RESULTS (validation split — test reserved for the final winner) ===")
    for r in results:
        if "error" in r:
            print(f"  {r['model']:14s} ERROR: {r['error'][:80]}")
        else:
            extra = (f"   [test mAP50={r['test_map50']} mAP50-95={r['test_map']}]"
                     if r.get("test_map50") is not None else "")
            print(f"  {r['model']:14s} val mAP50={r.get('val_map50','?')}  mAP50-95={r.get('val_map','?')}{extra}")
    print("\nwrote runs/modal_summary.json")
    print("download full artifacts:  modal volume get exam-detector-vol /runs ./runs/modal")
