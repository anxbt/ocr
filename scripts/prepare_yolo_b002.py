"""Build a YOLO dataset from scratch_dataset_batch_002 annotation.json files.

Reads each labeled item (has_problem_region != null) in priority_top_1000:
  annotation.json  -> regions[].box [x1,y1,x2,y2] (orig px) + image {width,height}
  item.json        -> split_group_key (for leakage-free train/val/test split)
  full_page.jpg    -> the image (copied into the YOLO tree)

Writes:
  data/yolo_b002/images/{train,val,test}/<item>.jpg
  data/yolo_b002/labels/{train,val,test}/<item>.txt   (YOLO: "cls cx cy w h" normalised)
  data/yolo_b002/data.yaml

Class modes:
  --mode single  (default)  all problem regions -> one class "scribble"
  --mode multi              keep the per-type labels (crossed_out, scribbled_out, ...)

Split is grouped by split_group_key so pages from the same submission never
straddle train/test. Clean pages (no regions) are kept as negatives (empty .txt).
Seed fixed for reproducibility.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
SRC = Path('/Users/rishav/Downloads/scratch_dataset_batch_002/priority_top_1000')
OUT = PROJECT_ROOT / 'data' / 'yolo_b002'
SEED = 42
SPLIT = (0.80, 0.10, 0.10)  # train, val, test

MULTI_CLASSES = ['crossed_out', 'scribbled_out', 'large_cut', 'overwritten', 'unclear', 'valid_answer']


def load_items():
    items = []
    for d in sorted(SRC.glob('scratch_batch_002_*')):
        ann_p = d / 'annotation.json'
        try:
            a = json.loads(ann_p.read_text())
        except Exception:
            continue
        if a.get('has_problem_region') is None:
            continue
        img_p = d / 'full_page.jpg'
        W = (a.get('image') or {}).get('width')
        H = (a.get('image') or {}).get('height')
        if not W or not H:
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            H, W = im.shape[:2]
        boxes = []
        for r in a.get('regions', []):
            b = r.get('box')
            if not b or len(b) != 4:
                continue
            boxes.append((r.get('label'), *b))
        try:
            it = json.loads((d / 'item.json').read_text())
            group = it.get('split_group_key') or it.get('submission_key') or d.name
        except Exception:
            group = d.name
        items.append({'name': d.name, 'img_path': img_p, 'boxes': boxes, 'W': W, 'H': H, 'group': group})
    return items


def split_by_group(items):
    groups = defaultdict(list)
    for it in items:
        groups[it['group']].append(it)
    keys = list(groups)
    random.Random(SEED).shuffle(keys)
    n = len(keys)
    n_tr = round(n * SPLIT[0])
    n_va = round(n * SPLIT[1])
    buckets = {'train': keys[:n_tr], 'val': keys[n_tr:n_tr + n_va], 'test': keys[n_tr + n_va:]}
    out = {'train': [], 'val': [], 'test': []}
    for sp, ks in buckets.items():
        for k in ks:
            out[sp].extend(groups[k])
    return out


def to_yolo_lines(it, mode):
    lines = []
    for label, x1, y1, x2, y2 in it['boxes']:
        if mode == 'single':
            cls = 0
        else:
            if label not in MULTI_CLASSES:
                continue
            cls = MULTI_CLASSES.index(label)
        W, H = it['W'], it['H']
        cx = (x1 + x2) / 2 / W
        cy = (y1 + y2) / 2 / H
        w = abs(x2 - x1) / W
        h = abs(y2 - y1) / H
        if w <= 0 or h <= 0:
            continue
        lines.append(f'{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['single', 'multi'], default='single')
    args = p.parse_args()

    items = load_items()
    print(f'Loaded {len(items)} labeled items')
    if not items:
        raise SystemExit('No labeled items found.')

    splits = split_by_group(items)
    if OUT.exists():
        shutil.rmtree(OUT)
    for sp in ('train', 'val', 'test'):
        (OUT / 'images' / sp).mkdir(parents=True, exist_ok=True)
        (OUT / 'labels' / sp).mkdir(parents=True, exist_ok=True)

    clscount = Counter()
    for sp, lst in splits.items():
        for it in lst:
            shutil.copy2(it['img_path'], OUT / 'images' / sp / f"{it['name']}.jpg")
            lines = to_yolo_lines(it, args.mode)
            (OUT / 'labels' / sp / f"{it['name']}.txt").write_text('\n'.join(lines) + ('\n' if lines else ''))
            for ln in lines:
                clscount[int(ln.split()[0])] += 1

    names = ['scribble'] if args.mode == 'single' else MULTI_CLASSES
    yaml = (
        f'# YOLO dataset - scratch_dataset_batch_002 priority_top_1000 ({args.mode}-class)\n'
        f'path: {OUT}\n'
        'train: images/train\n'
        'val:   images/val\n'
        'test:  images/test\n\n'
        f'nc: {len(names)}\n'
        f'names: {names}\n'
    )
    (OUT / 'data.yaml').write_text(yaml)

    print(f'\nmode: {args.mode}-class  ->  names={names}')
    for sp in ('train', 'val', 'test'):
        n_img = len(list((OUT / 'images' / sp).glob('*.jpg')))
        n_box = 0
        for f in (OUT / 'labels' / sp).glob('*.txt'):
            n_box += len([l for l in f.read_text().splitlines() if l.strip()])
        print(f'  {sp:5s} {n_img} images / {n_box} boxes')
    print('class box counts:', dict(clscount))
    print(f'\nwrote {OUT}/data.yaml')


if __name__ == '__main__':
    main()
