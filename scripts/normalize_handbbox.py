"""Normalize the hand-bboxed FinalData (4 review batches) into ONE clean dataset.

The 4 batches under hand-bboxed/FinalData/ each have images/<id>.jpg +
annotations/<id>.json. The numeric <id> equals the original scratch_batch_002
source id, so the SAME id across batches is the SAME source page — at different
review levels. We merge into one folder, deduping overlapping ids by keeping the
most-reviewed version.

Review priority (higher wins on overlap):
  3  ageebs_crosschecked_final          (crosschecked, final)
  2  reviewed_anubrat_...               (reviewed)
  1  annotated_training_amar_...reviewed (reviewed)
  0  annotated_training_1501_2045        (base annotated)

Output (non-destructive — originals untouched):
  data/manually_bbox_data/images/<id>.jpg
  data/manually_bbox_data/annotations/<id>.json
  data/manually_bbox_data/manifest.csv
  data/manually_bbox_data/dedup_report.txt

Run with --dry-run first to see counts; drop it to actually copy.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path('/Users/rishav/Downloads/hand-bboxed/FinalData')
OUT = Path('/Users/rishav/Desktop/exam-ocr-pipeline/data/manually_bbox_data')

# batch dir name -> (priority, short_label)
PRIORITY = {
    'ageebs_crosschecked_final': (3, 'ageebs_crosschecked'),
    'reviewed_anubrat_annotated_training_0001_0483_amar_reviewed_Partial_200': (2, 'anubrat_reviewed'),
    'annotated_training_amar_0001_1000-o-424-reviewed': (1, 'amar_reviewed'),
    'annotated_training_1501_2045': (0, 'annotated_1501_2045'),
}
IMG_EXTS = {'.jpg', '.jpeg', '.png'}


def collect():
    """Return dict id -> chosen record, plus collision log and skip log."""
    best = {}
    collisions = defaultdict(list)
    skipped = []
    for batch_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
        name = batch_dir.name
        if name not in PRIORITY:
            skipped.append((name, '*', 'unknown batch dir (not in PRIORITY)'))
            continue
        prio, short = PRIORITY[name]
        ann_dir, img_dir = batch_dir / 'annotations', batch_dir / 'images'
        for ann in sorted(ann_dir.glob('*.json')):
            stem = ann.stem
            img = next((img_dir / f'{stem}{e}' for e in IMG_EXTS if (img_dir / f'{stem}{e}').exists()), None)
            if img is None:
                skipped.append((short, stem, 'annotation has no matching image'))
                continue
            rec = {'id': stem, 'batch': short, 'prio': prio, 'img': img, 'ann': ann}
            if stem in best:
                collisions[stem].append((short, prio))
                collisions[stem].append((best[stem]['batch'], best[stem]['prio']))
                if prio > best[stem]['prio']:
                    best[stem] = rec
            else:
                best[stem] = rec
    return best, collisions, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='report only, do not copy')
    args = ap.parse_args()

    best, collisions, skipped = collect()
    ids = sorted(best)

    per_batch = Counter(r['batch'] for r in best.values())
    label_counts = Counter()
    region_total = 0
    rows = []
    for i in ids:
        r = best[i]
        try:
            a = json.loads(r['ann'].read_text())
        except Exception:
            skipped.append((r['batch'], i, 'unreadable annotation json'))
            continue
        regs = a.get('regions', [])
        labels = [reg.get('label') for reg in regs]
        for l in labels:
            label_counts[l] += 1
        region_total += len(regs)
        img = a.get('image', {})
        rows.append({
            'id': i, 'source_batch': r['batch'],
            'width': img.get('width', ''), 'height': img.get('height', ''),
            'n_regions': len(regs), 'labels': '|'.join(sorted(set(filter(None, labels)))),
            'has_problem_region': a.get('has_problem_region'),
        })

    print('=== NORMALIZE hand-bboxed/FinalData ===')
    print(f'unique source ids kept: {len(ids)}')
    print(f'kept per batch: {dict(per_batch)}')
    print(f'ids appearing in >1 batch (deduped): {len(collisions)}')
    if collisions:
        for cid, lst in list(collisions.items())[:8]:
            print(f'   id {cid}: seen in {sorted(set(lst))} -> kept {best[cid]["batch"]}')
    print(f'total regions: {region_total}')
    print(f'label counts: {dict(label_counts)}')
    if skipped:
        print(f'skipped: {len(skipped)} (e.g. {skipped[:5]})')

    if args.dry_run:
        print('\n[dry-run] nothing copied. Re-run without --dry-run to write to', OUT)
        return

    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    (OUT / 'annotations').mkdir(parents=True, exist_ok=True)
    for i in ids:
        r = best[i]
        shutil.copy2(r['img'], OUT / 'images' / f'{i}{r["img"].suffix.lower()}')
        shutil.copy2(r['ann'], OUT / 'annotations' / f'{i}.json')

    with (OUT / 'manifest.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'source_batch', 'width', 'height',
                                          'n_regions', 'labels', 'has_problem_region'])
        w.writeheader(); w.writerows(rows)

    with (OUT / 'dedup_report.txt').open('w') as f:
        f.write(f'unique ids: {len(ids)}\nkept per batch: {dict(per_batch)}\n')
        f.write(f'label counts: {dict(label_counts)}\n\ndeduped ids ({len(collisions)}):\n')
        for cid, lst in sorted(collisions.items()):
            f.write(f'  {cid}: seen {sorted(set(lst))} -> kept {best[cid]["batch"]}\n')
        if skipped:
            f.write(f'\nskipped ({len(skipped)}):\n')
            for s in skipped:
                f.write(f'  {s}\n')

    print(f'\nWrote {len(ids)} images + annotations to {OUT}')
    print(f'manifest: {OUT}/manifest.csv   dedup report: {OUT}/dedup_report.txt')


if __name__ == '__main__':
    main()
