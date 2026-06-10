"""Synthetic strikethrough data generator (HandWritten Blots, after Shonenkov et al. 2021).

Takes real exam-page backgrounds, finds handwriting regions, draws synthetic
strikethrough / scribble strokes over a random subset, and records the struck
regions as YOLO boxes. Because we draw the strokes, the labels are free + exact.

Use: pretrain YOLO on this synthetic set, then fine-tune on the real human labels.

  python scripts/synth_blots.py --n 1000                  # full synthetic set
  python scripts/synth_blots.py --n 30 --out data/yolo_synth_preview  # quick preview

Stroke "kind" maps to our label types (single-class output by default):
  crossed_out   = 1 strikethrough stroke across a line
  scribbled_out = many overlapping strokes (dense)
  large_cut     = one long diagonal stroke across a tall region

Note: backgrounds may contain REAL scribbles we don't label -> mild label noise.
That's fine for PRETRAINING; the real-data fine-tune corrects it.
"""
from __future__ import annotations

import argparse
import glob
import random
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
DEFAULT_SRC = '/Users/rishav/Downloads/scratch_dataset_batch_002/priority_top_1000'
PEN_COLORS = [(40, 30, 30), (90, 40, 30), (30, 30, 120), (20, 20, 20)]  # BGR pen-ish


def find_text_regions(img):
    """Return candidate handwriting line/word boxes [x1,y1,x2,y2] via morphology."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 50 or h < 14 or h > 160:
            continue
        if w * h < 1200:
            continue
        if w > 0.95 * W and h > 0.5 * H:
            continue
        boxes.append([x, y, x + w, y + h])
    return boxes


def bezier(ctrl, num=60):
    p = np.array(ctrl, float)
    t = np.linspace(0, 1, num)[:, None]
    b = ((1 - t) ** 3) * p[0] + 3 * ((1 - t) ** 2) * t * p[1] \
        + 3 * (1 - t) * (t ** 2) * p[2] + (t ** 3) * p[3]
    return b.astype(np.int32)


def _stroke(overlay, x1, y1, x2, y2, color, thick):
    midy = (y1 + y2) / 2
    jitter = (y2 - y1) * 0.35 + 4
    ctrl = [
        (x1, midy + random.uniform(-jitter, jitter)),
        (x1 + (x2 - x1) * 0.33, midy + random.uniform(-jitter, jitter)),
        (x1 + (x2 - x1) * 0.66, midy + random.uniform(-jitter, jitter)),
        (x2, midy + random.uniform(-jitter, jitter)),
    ]
    pts = bezier(ctrl)
    cv2.polylines(overlay, [pts], False, color, thick, cv2.LINE_AA)


def draw_blot(img, box, kind):
    x1, y1, x2, y2 = box
    overlay = img.copy()
    color = random.choice(PEN_COLORS)
    alpha = random.uniform(0.80, 0.95)
    if kind == 'crossed_out':
        _stroke(overlay, x1 + 3, y1, x2 - 3, y2, color, random.randint(2, 4))
    elif kind == 'scribbled_out':
        for _ in range(random.randint(5, 11)):
            ax1 = random.randint(x1, x1 + max(1, (x2 - x1) // 3))
            ax2 = random.randint(x2 - max(1, (x2 - x1) // 3), x2)
            _stroke(overlay, ax1, y1, ax2, y2, color, random.randint(2, 4))
    elif kind == 'large_cut':
        if random.random() < 0.5:
            _stroke(overlay, x1, y1, x2, y2, color, random.randint(3, 5))
        else:
            _stroke(overlay, x1, y2, x2, y1, color, random.randint(3, 5))
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
    return [x1, y1, x2, y2]


def merge_tall(boxes):
    if len(boxes) < 2:
        return None
    boxes = sorted(boxes, key=lambda b: b[1])
    k = random.randint(2, min(4, len(boxes)))
    s = random.randint(0, len(boxes) - k)
    chunk = boxes[s:s + k]
    x1 = min(b[0] for b in chunk); y1 = min(b[1] for b in chunk)
    x2 = max(b[2] for b in chunk); y2 = max(b[3] for b in chunk)
    return [x1, y1, x2, y2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=DEFAULT_SRC)
    p.add_argument('--n', type=int, default=1000)
    p.add_argument('--out', default=str(PROJECT_ROOT / 'data' / 'yolo_synth'))
    p.add_argument('--viz', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)

    bgs = sorted(glob.glob(f'{args.src}/**/full_page.jpg', recursive=True))
    if not bgs:
        bgs = sorted(glob.glob(f'{args.src}/**/*.jpg', recursive=True))
    if not bgs:
        raise SystemExit(f'No background images under {args.src}')
    print(f'{len(bgs)} background images available')

    out = Path(args.out)
    (out / 'images' / 'train').mkdir(parents=True, exist_ok=True)
    (out / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    viz = out / '_viz'; viz.mkdir(exist_ok=True)

    KINDS = ['crossed_out'] * 6 + ['scribbled_out'] * 3 + ['large_cut'] * 1
    made = 0
    attempts = 0
    while made < args.n and attempts < args.n * 4:
        attempts += 1
        bg = cv2.imread(random.choice(bgs))
        if bg is None:
            continue
        H, W = bg.shape[:2]
        regions = find_text_regions(bg)
        if len(regions) < 2:
            continue
        img = bg.copy()
        chosen_boxes = []
        n_marks = random.randint(1, min(4, len(regions)))
        for _ in range(n_marks):
            kind = random.choice(KINDS)
            if kind == 'large_cut':
                box = merge_tall(regions) or random.choice(regions)
            else:
                box = random.choice(regions)
            box = draw_blot(img, box, kind)
            chosen_boxes.append(box)

        name = f'synth_{made:05d}'
        cv2.imwrite(str(out / 'images' / 'train' / f'{name}.jpg'), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        lines = []
        for x1, y1, x2, y2 in chosen_boxes:
            cx = (x1 + x2) / 2 / W; cy = (y1 + y2) / 2 / H
            w = abs(x2 - x1) / W; h = abs(y2 - y1) / H
            lines.append(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
        (out / 'labels' / 'train' / f'{name}.txt').write_text('\n'.join(lines) + '\n')

        if made < args.viz:
            v = img.copy()
            for x1, y1, x2, y2 in chosen_boxes:
                cv2.rectangle(v, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.imwrite(str(viz / f'{name}.jpg'), v, [cv2.IMWRITE_JPEG_QUALITY, 85])
        made += 1
        if made % 100 == 0:
            print(f'  generated {made}/{args.n}', flush=True)

    (out / 'data.yaml').write_text(
        f'# synthetic strikethrough (HandWritten Blots) for YOLO pretraining\n'
        f'path: {out}\ntrain: images/train\nval: images/train\n\nnc: 1\nnames: [scribble]\n'
    )
    print(f'\nDone: {made} synthetic pages -> {out}')
    print(f'Previews with boxes: {viz}')


if __name__ == '__main__':
    main()
