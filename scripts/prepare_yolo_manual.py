"""Build the 6-class YOLO dataset from data/manually_bbox_data/ (the normalized golden set).

Input (flat, produced by normalize_hand_bbox.py):
  data/manually_bbox_data/manifest.csv   (serial_id,new_stem,...,is_primary)
  data/manually_bbox_data/images/<stem>.jpg
  data/manually_bbox_data/annotations/<stem>.json   (has_problem_region, regions[{label, box [x1,y1,x2,y2]}])

Only rows with is_primary==1 are used (the 1,494 unique pages; exact-dup copies dropped
so no duplicate can leak across the split).

Output:
  data/yolo_manual/images/{train,val,test}/<stem>.jpg
  data/yolo_manual/labels/{train,val,test}/<stem>.txt   (YOLO "cls cx cy w h" normalized)
  data/yolo_manual/data.yaml
  data/yolo_manual/split.json    (frozen file lists — the single judge for every model)

Split note: the golden annotations carry no per-submission key, so we split per-IMAGE
(each page is a distinct scan; is_primary already removed exact duplicates). 80/10/10, seed 42.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
SRC = PROJECT_ROOT / 'data' / 'manually_bbox_data'
OUT = PROJECT_ROOT / 'data' / 'yolo_manual'
SEED = 42
SPLIT = (0.80, 0.10, 0.10)  # train, val, test

# Fixed class order (must match prepare_yolo_b002.py + SPEC §4 so class ids are stable everywhere)
CLASSES = ['crossed_out', 'scribbled_out', 'large_cut', 'overwritten', 'unclear', 'valid_answer']


def load_items():
    items, skipped, unknown = [], [], Counter()
    rows = list(csv.DictReader((SRC / 'manifest.csv').open()))
    for r in rows:
        if r.get('is_primary') != '1':
            continue
        stem = r['new_stem']
        img_p = SRC / 'images' / f'{stem}.jpg'
        ann_p = SRC / 'annotations' / f'{stem}.json'
        if not img_p.exists() or not ann_p.exists():
            skipped.append(stem)
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            skipped.append(stem)
            continue
        H, W = im.shape[:2]
        try:
            a = json.loads(ann_p.read_text())
        except Exception:
            skipped.append(stem)
            continue
        boxes = []
        for rg in a.get('regions', []):
            b = rg.get('box')
            label = rg.get('label')
            if not b or len(b) != 4:
                continue
            if label not in CLASSES:
                unknown[label] += 1
                continue
            boxes.append((label, *b))
        items.append({'stem': stem, 'img_path': img_p, 'boxes': boxes, 'W': W, 'H': H})
    return items, skipped, unknown


def split_items(items):
    stems = [it['stem'] for it in items]
    random.Random(SEED).shuffle(stems)
    n = len(stems)
    n_tr = round(n * SPLIT[0])
    n_va = round(n * SPLIT[1])
    sel = {'train': set(stems[:n_tr]),
           'val': set(stems[n_tr:n_tr + n_va]),
           'test': set(stems[n_tr + n_va:])}
    out = {'train': [], 'val': [], 'test': []}
    for it in items:
        for sp, s in sel.items():
            if it['stem'] in s:
                out[sp].append(it)
                break
    return out


def to_yolo_lines(it):
    lines = []
    W, H = it['W'], it['H']
    for label, x1, y1, x2, y2 in it['boxes']:
        cls = CLASSES.index(label)
        cx = (x1 + x2) / 2 / W
        cy = (y1 + y2) / 2 / H
        w = abs(x2 - x1) / W
        h = abs(y2 - y1) / H
        if w <= 0 or h <= 0:
            continue
        lines.append(f'{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
    return lines


def main():
    items, skipped, unknown = load_items()
    print(f'Loaded {len(items)} primary items  (skipped {len(skipped)})')
    if unknown:
        print(f'  WARNING unknown labels (dropped): {dict(unknown)}')
    if not items:
        raise SystemExit('No items found — check data/manually_bbox_data.')

    splits = split_items(items)
    if OUT.exists():
        shutil.rmtree(OUT)
    for sp in ('train', 'val', 'test'):
        (OUT / 'images' / sp).mkdir(parents=True, exist_ok=True)
        (OUT / 'labels' / sp).mkdir(parents=True, exist_ok=True)

    per_split_cls = {sp: Counter() for sp in splits}
    frozen = {}
    for sp, lst in splits.items():
        frozen[sp] = sorted(it['stem'] for it in lst)
        for it in lst:
            shutil.copy2(it['img_path'], OUT / 'images' / sp / f"{it['stem']}.jpg")
            lines = to_yolo_lines(it)
            (OUT / 'labels' / sp / f"{it['stem']}.txt").write_text(
                '\n'.join(lines) + ('\n' if lines else ''))
            for ln in lines:
                per_split_cls[sp][CLASSES[int(ln.split()[0])]] += 1

    (OUT / 'data.yaml').write_text(
        f'# 6-class YOLO dataset - manually_bbox_data (golden, is_primary only)\n'
        f'path: {OUT}\n'
        'train: images/train\n'
        'val:   images/val\n'
        'test:  images/test\n\n'
        f'nc: {len(CLASSES)}\n'
        f'names: {CLASSES}\n')
    (OUT / 'split.json').write_text(json.dumps(
        {'seed': SEED, 'split': SPLIT, 'classes': CLASSES, 'files': frozen}, indent=2))

    print(f'\nclasses (id order): {CLASSES}')
    for sp in ('train', 'val', 'test'):
        n_img = len(frozen[sp])
        n_box = sum(per_split_cls[sp].values())
        print(f'  {sp:5s} {n_img:4d} images / {n_box:5d} boxes  {dict(per_split_cls[sp])}')
    print(f'\nwrote {OUT}/data.yaml + split.json (frozen test = {len(frozen["test"])} images)')


if __name__ == '__main__':
    main()
