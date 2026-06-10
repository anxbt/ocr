"""Normalize the hand-bboxed golden data into one serial-ordered folder.

Source layout (4 reviewer batches under FinalData/):
  <batch>/images/<NNNN>.jpg
  <batch>/annotations/<NNNN>.json     (the annotation contract: has_problem_region, regions[...])
  <batch>/manifest.csv

This is NON-DESTRUCTIVE: it copies (never moves/deletes) into
  data/manually_bbox_data/
    images/img_0001.jpg ... img_NNNN.jpg
    annotations/img_0001.json ... img_NNNN.json
    manifest.csv   (full provenance + duplicate flags)

Serial IDs are assigned in ascending order (batch order, then numeric stem).
Exact-content duplicates (by md5) are KEPT but flagged so the later
train/val/test step can drop them and keep the most-reviewed copy.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

SRC = Path('/Users/rishav/Downloads/hand-bboxed/FinalData')
OUT = Path('/Users/rishav/Desktop/exam-ocr-pipeline/data/manually_bbox_data')

# Batch order = serial ordering. Trust rank (higher = preferred copy of a duplicate).
BATCHES = [
    ('annotated_training_amar_0001_1000-o-424-reviewed', 2),
    ('reviewed_anubrat_annotated_training_0001_0483_amar_reviewed_Partial_200', 3),
    ('ageebs_crosschecked_final', 4),
    ('annotated_training_1501_2045', 1),
]


def md5(path: Path) -> str:
    h = hashlib.md5()
    h.update(path.read_bytes())
    return h.hexdigest()


def main():
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    (OUT / 'annotations').mkdir(parents=True, exist_ok=True)

    # 1) gather all paired (image, annotation) items in batch order, sorted by numeric stem
    items = []
    for batch, trust in BATCHES:
        bdir = SRC / batch
        imgs = sorted((bdir / 'images').glob('*.jpg'),
                      key=lambda p: int(p.stem) if p.stem.isdigit() else 1 << 30)
        for img in imgs:
            ann = bdir / 'annotations' / f'{img.stem}.json'
            if not ann.exists():
                print(f'  [skip] no annotation for {batch}/{img.name}')
                continue
            items.append({'batch': batch, 'trust': trust, 'orig': img.stem,
                          'img': img, 'ann': ann})

    # 2) md5 + region count + duplicate grouping
    by_hash = {}
    for it in items:
        it['md5'] = md5(it['img'])
        try:
            a = json.loads(it['ann'].read_text())
            it['n_regions'] = len(a.get('regions', []))
        except Exception:
            it['n_regions'] = -1  # unparseable annotation
        by_hash.setdefault(it['md5'], []).append(it)

    # primary = highest-trust copy within each md5 group (tie-break: first seen)
    for gi, (h, group) in enumerate(by_hash.items()):
        primary = max(group, key=lambda x: x['trust'])
        for it in group:
            it['is_primary'] = (it is primary)
            it['dup_group'] = gi if len(group) > 1 else ''

    # 3) copy with serial names + write manifest
    rows = []
    for i, it in enumerate(items, 1):
        new_stem = f'img_{i:04d}'
        shutil.copy2(it['img'], OUT / 'images' / f'{new_stem}.jpg')
        shutil.copy2(it['ann'], OUT / 'annotations' / f'{new_stem}.json')
        rows.append({
            'serial_id': i, 'new_stem': new_stem,
            'source_batch': it['batch'], 'original_id': it['orig'],
            'n_regions': it['n_regions'], 'image_md5': it['md5'],
            'dup_group': it['dup_group'], 'is_primary': int(it['is_primary']),
        })

    with (OUT / 'manifest.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 4) summary
    total = len(rows)
    uniq = len(by_hash)
    dups = total - uniq
    unparsed = sum(1 for r in rows if r['n_regions'] == -1)
    print(f'\nNormalized {total} items -> {OUT}')
    print(f'  unique images (md5): {uniq}   duplicate copies flagged: {dups}')
    print(f'  primaries (dedup-ready set): {sum(r["is_primary"] for r in rows)}')
    if unparsed:
        print(f'  WARNING: {unparsed} annotations failed to parse (n_regions=-1)')
    print('  per-batch:')
    for batch, _ in BATCHES:
        n = sum(1 for r in rows if r['source_batch'] == batch)
        print(f'    {batch}: {n}')
    print(f'\nManifest: {OUT}/manifest.csv')


if __name__ == '__main__':
    main()
