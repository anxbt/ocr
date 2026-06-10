"""Evaluate the trained YOLOv11n Tier 1 baseline on the held-out test split.

Reads:
  runs/detect/tier1_baseline/weights/best.pt   trained model
  data/yolo/data.yaml                          dataset spec
  data/yolo/images/test/*.jpg                  10 test images

Writes:
  outputs_yolo_test/<stem>_pred.png      bbox visualisation per test image
                                          (predicted bboxes in green=valid_answer,
                                          red=cancelled; ground truth in dashed
                                          gray for comparison)
  outputs_yolo_test/report.md            full Markdown report:
                                          - per-class precision/recall/mAP
                                          - aggregate mAP@0.5 and mAP@0.5:0.95
                                          - CPU inference latency
                                          - model file size
                                          - confusion matrix path
                                          - pass/fail vs Tier 1 criteria
"""
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
WEIGHTS  = PROJECT_ROOT / 'runs' / 'detect' / 'tier1_baseline' / 'weights' / 'best.pt'
DATA_YAML = PROJECT_ROOT / 'data' / 'yolo' / 'data.yaml'
TEST_IMG_DIR = PROJECT_ROOT / 'data' / 'yolo' / 'images' / 'test'
TEST_LAB_DIR = PROJECT_ROOT / 'data' / 'yolo' / 'labels' / 'test'
OUT_DIR  = PROJECT_ROOT / 'outputs_yolo_test'

CLASS_COLOURS = {
    0: (0,   0, 255),   # cancelled    -> red
    1: (0, 200,   0),   # valid_answer -> green
}
CLASS_NAMES = ['cancelled', 'valid_answer']

CONF_THRESHOLD = 0.25
IMG_SIZE = 1280
DISPLAY_W_CAP = 1200

# Tier 1 pass criteria (from the plan)
PASS_MAP50      = 0.30
PASS_VA_PREC    = 0.50
PASS_CPU_MS     = 200


def draw_box(img, x1, y1, x2, y2, colour, label, thickness=4):
    cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(img, (x1, max(0, y1 - th - 10)),
                  (x1 + tw + 8, y1), colour, -1)
    cv2.putText(img, label, (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def draw_gt_box(img, x1, y1, x2, y2, label, thickness=2):
    """Draw ground-truth as a dashed gray box for comparison."""
    grey = (140, 140, 140)
    step = 12
    for x in range(x1, x2, step * 2):
        cv2.line(img, (x, y1), (min(x + step, x2), y1), grey, thickness)
        cv2.line(img, (x, y2), (min(x + step, x2), y2), grey, thickness)
    for y in range(y1, y2, step * 2):
        cv2.line(img, (x1, y), (x1, min(y + step, y2)), grey, thickness)
        cv2.line(img, (x2, y), (x2, min(y + step, y2)), grey, thickness)
    cv2.putText(img, f'GT {label}', (x1 + 4, y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, grey, 1)


def yolo_to_pixel(line: str, w: int, h: int):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    cid = int(parts[0])
    xc, yc, bw, bh = map(float, parts[1:])
    x1 = max(0, int((xc - bw / 2) * w))
    y1 = max(0, int((yc - bh / 2) * h))
    x2 = min(w, int((xc + bw / 2) * w))
    y2 = min(h, int((yc + bh / 2) * h))
    return cid, (x1, y1, x2, y2)


def main():
    if not WEIGHTS.exists():
        raise SystemExit(f'No trained model at {WEIGHTS}. Run train_tier1.sh first.')

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(WEIGHTS))
    model_size_mb = WEIGHTS.stat().st_size / (1024 * 1024)
    print(f'Loaded {WEIGHTS}  ({model_size_mb:.2f} MB)')

    # ---- 1. Run Ultralytics' built-in val on the test split ----
    print('\nRunning model.val() on test split...')
    metrics = model.val(
        data=str(DATA_YAML),
        split='test',
        imgsz=IMG_SIZE,
        device='cpu',
        verbose=False,
        save_json=False,
    )

    map50    = float(metrics.box.map50)
    map5095  = float(metrics.box.map)
    per_class_p  = {CLASS_NAMES[i]: float(v) for i, v in enumerate(metrics.box.p)}
    per_class_r  = {CLASS_NAMES[i]: float(v) for i, v in enumerate(metrics.box.r)}
    per_class_ap = {CLASS_NAMES[i]: float(v) for i, v in enumerate(metrics.box.ap50)}

    print(f'  mAP@0.5     : {map50:.3f}')
    print(f'  mAP@0.5:0.95: {map5095:.3f}')
    for cls in CLASS_NAMES:
        print(f'  {cls:<14} P={per_class_p[cls]:.3f}  R={per_class_r[cls]:.3f}  '
              f'mAP50={per_class_ap[cls]:.3f}')

    # ---- 2. CPU inference latency ----
    test_images = sorted(TEST_IMG_DIR.glob('*.jpg'))
    if not test_images:
        raise SystemExit(f'No test images in {TEST_IMG_DIR}')

    # warmup
    _ = model.predict(str(test_images[0]), imgsz=IMG_SIZE, device='cpu',
                      conf=CONF_THRESHOLD, verbose=False)

    latencies_ms = []
    for img_path in test_images:
        t0 = time.perf_counter()
        _ = model.predict(str(img_path), imgsz=IMG_SIZE, device='cpu',
                          conf=CONF_THRESHOLD, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000)
    mean_ms   = sum(latencies_ms) / len(latencies_ms)
    median_ms = sorted(latencies_ms)[len(latencies_ms) // 2]
    print(f'\nCPU inference: mean={mean_ms:.0f} ms  median={median_ms:.0f} ms')

    # ---- 3. Render predictions on each test image ----
    print(f'\nRendering predictions to {OUT_DIR}')
    for img_path in test_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_path = TEST_LAB_DIR / f'{img_path.stem}.txt'
        if gt_path.exists():
            for line in gt_path.read_text().splitlines():
                parsed = yolo_to_pixel(line, w, h)
                if parsed is None:
                    continue
                cid, (x1, y1, x2, y2) = parsed
                draw_gt_box(img, x1, y1, x2, y2, CLASS_NAMES[cid])

        results = model.predict(str(img_path), imgsz=IMG_SIZE, device='cpu',
                                conf=CONF_THRESHOLD, verbose=False)
        for r in results:
            for box in r.boxes:
                cid = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                colour = CLASS_COLOURS.get(cid, (255, 255, 255))
                label = f'{CLASS_NAMES[cid]} {conf:.2f}'
                draw_box(img, x1, y1, x2, y2, colour, label)

        n_pred = sum(len(r.boxes) for r in results)
        n_gt = len([l for l in gt_path.read_text().splitlines() if l.strip()]) if gt_path.exists() else 0
        banner = f'{img_path.name}  |  pred={n_pred}  GT={n_gt}'
        (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (0, 0), (min(tw + 20, w), th + 20), (0, 0, 0), -1)
        cv2.putText(img, banner, (10, th + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if img.shape[1] > DISPLAY_W_CAP:
            scale = DISPLAY_W_CAP / img.shape[1]
            img = cv2.resize(img, (DISPLAY_W_CAP, int(img.shape[0] * scale)))
        cv2.imwrite(str(OUT_DIR / f'{img_path.stem}_pred.png'), img)

    # ---- 4. Pass/fail vs the plan's Tier 1 criteria ----
    passes = {
        'mAP@0.5 > 0.30':
            (map50 > PASS_MAP50, f'got {map50:.3f}, target > {PASS_MAP50}'),
        'valid_answer precision > 0.50':
            (per_class_p.get('valid_answer', 0) > PASS_VA_PREC,
             f"got {per_class_p.get('valid_answer', 0):.3f}, target > {PASS_VA_PREC}"),
        'CPU inference < 200 ms':
            (median_ms < PASS_CPU_MS, f'got {median_ms:.0f} ms median, target < {PASS_CPU_MS} ms'),
    }

    # ---- 5. Write the Markdown report ----
    cm_src = PROJECT_ROOT / 'runs' / 'detect' / 'tier1_baseline' / 'confusion_matrix.png'
    cm_note = f' (see `{cm_src}`)' if cm_src.exists() else ''

    md_lines = [
        '# Tier 1 YOLOv11n Evaluation Report',
        '',
        f'**Model:** `{WEIGHTS}`',
        f'**File size:** {model_size_mb:.2f} MB',
        f'**Test split:** {len(test_images)} held-out images',
        '',
        '## Aggregate metrics',
        '',
        f'- **mAP@0.5**     : `{map50:.3f}`',
        f'- **mAP@0.5:0.95**: `{map5095:.3f}`',
        '',
        '## Per-class metrics',
        '',
        '| Class | Precision | Recall | mAP@0.5 |',
        '|---|---:|---:|---:|',
    ]
    for cls in CLASS_NAMES:
        md_lines.append(
            f'| `{cls}` | {per_class_p[cls]:.3f} | {per_class_r[cls]:.3f} | {per_class_ap[cls]:.3f} |'
        )
    md_lines += [
        '',
        '## CPU inference latency',
        '',
        f'- Mean: {mean_ms:.0f} ms / image',
        f'- Median: {median_ms:.0f} ms / image',
        f'- Sample size: {len(latencies_ms)} test images',
        '',
        f'## Confusion matrix{cm_note}',
        '',
        '## Tier 1 pass criteria',
        '',
        '| Criterion | Pass | Detail |',
        '|---|---|---|',
    ]
    for crit, (ok, detail) in passes.items():
        md_lines.append(f'| {crit} | {"PASS" if ok else "FAIL"} | {detail} |')

    md_lines += [
        '',
        '## Notes',
        '',
        '- Predictions for each test image rendered to `outputs_yolo_test/*_pred.png`',
        '- Coloured bboxes = predictions (red=cancelled, green=valid_answer)',
        '- Dashed gray bboxes = ground truth (from Qwen labels)',
        '- Compare visually to spot systematic failures',
    ]

    report = '\n'.join(md_lines) + '\n'
    (OUT_DIR / 'report.md').write_text(report)
    print(f'\nReport: {OUT_DIR}/report.md')
    print('\n=== Tier 1 pass/fail ===')
    for crit, (ok, detail) in passes.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {crit} - {detail}")


if __name__ == '__main__':
    main()
