"""Prepare the YOLO dataset for Tier 1 training.

Reads:
  data/labels_v2/*.txt           96 source labels (6-class scheme)
  data/classes_v2.txt            original 6 class names
  <IMAGES_DIR>/<stem>.jpg        original images

Writes:
  data/yolo/images/{train,val,test}/<stem>.jpg     copied source images
  data/yolo/labels/{train,val,test}/<stem>.txt     re-mapped 3-class labels
  data/yolo/data.yaml                              Ultralytics config
  data/yolo/split.json                             audit log of which image
                                                   went to which split

Class re-mapping (6 -> 2 trainable + 2 dropped):
  0 crossed_out     -> 0 cancelled
  1 cancelled_work  -> 0 cancelled
  2 scribbled_out   -> 0 cancelled
  3 overwritten     -> DROP (0 training examples)
  4 unclear         -> DROP (0 training examples)
  5 valid_answer    -> 1 valid_answer

Split: stratified by (has_cancelled, has_valid_answer) so train/val/test
each see all class combinations. Fixed seed=42 for reproducibility.

Images with NO label file (4 labeling_failed cases) are excluded.
Images with EMPTY label files (17 clean pages) ARE included as negatives.
"""
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
IMAGES_DIR   = Path('/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images')
SRC_LABELS   = PROJECT_ROOT / 'data' / 'labels_v2'
SRC_CLASSES  = PROJECT_ROOT / 'data' / 'classes_v2.txt'
YOLO_ROOT    = PROJECT_ROOT / 'data' / 'yolo'

SEED        = 42
SPLIT_TRAIN = 76
SPLIT_VAL   = 10
SPLIT_TEST  = 10

# 6-class index -> new class index ( -1 = drop )
OLD_TO_NEW = {
    0: 0,   # crossed_out    -> cancelled
    1: 0,   # cancelled_work -> cancelled
    2: 0,   # scribbled_out  -> cancelled
    3: -1,  # overwritten    -> drop
    4: -1,  # unclear        -> drop
    5: 1,   # valid_answer   -> valid_answer
}
NEW_CLASSES = ['cancelled', 'valid_answer']


def remap_label_file(text: str) -> str:
    """Convert a 6-class YOLO label file's text into 3-class (2 trainable)."""
    out_lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        old_cid = int(parts[0])
        new_cid = OLD_TO_NEW.get(old_cid, -1)
        if new_cid < 0:
            continue
        out_lines.append(f'{new_cid} ' + ' '.join(parts[1:]))
    return '\n'.join(out_lines) + ('\n' if out_lines else '')


def stratification_key(label_text: str) -> tuple:
    """Return (has_cancelled, has_valid_answer) for splitting."""
    has_c = has_v = False
    for line in label_text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        if cid == 0:
            has_c = True
        elif cid == 1:
            has_v = True
    return (has_c, has_v)


def split_stratified(stems_by_stratum: dict, sizes: tuple) -> dict:
    """Return {split_name: [stems]} stratified across strata.

    sizes = (n_train, n_val, n_test). Within each stratum we randomly
    allocate items proportional to those sizes.
    """
    rng = random.Random(SEED)
    n_train, n_val, n_test = sizes
    total = n_train + n_val + n_test
    splits = {'train': [], 'val': [], 'test': []}

    for stratum, stems in stems_by_stratum.items():
        stems = list(stems)
        rng.shuffle(stems)
        n = len(stems)
        n_tr = round(n * n_train / total)
        n_va = round(n * n_val / total)
        n_te = n - n_tr - n_va
        if n_te < 0:
            n_va += n_te
            n_te = 0
        splits['train'].extend(stems[:n_tr])
        splits['val'].extend(stems[n_tr:n_tr + n_va])
        splits['test'].extend(stems[n_tr + n_va:])

    for split_name, items in splits.items():
        rng.shuffle(items)
    return splits


def main():
    src_classes = SRC_CLASSES.read_text().strip().splitlines()
    assert src_classes == [
        'crossed_out', 'cancelled_work', 'scribbled_out',
        'overwritten', 'unclear', 'valid_answer',
    ], f'Unexpected source classes: {src_classes}'

    label_files = sorted(SRC_LABELS.glob('*.txt'))
    print(f'Source: {len(label_files)} label files in {SRC_LABELS}')

    stems_by_stratum: dict = defaultdict(list)
    remapped = {}
    for lf in label_files:
        src_img = IMAGES_DIR / f'{lf.stem}.jpg'
        if not src_img.exists():
            print(f'  [SKIP] {lf.stem} - source image not found')
            continue
        new_text = remap_label_file(lf.read_text())
        remapped[lf.stem] = new_text
        stratum = stratification_key(new_text)
        stems_by_stratum[stratum].append(lf.stem)

    print(f'\nStratification:')
    for k, v in sorted(stems_by_stratum.items()):
        has_c, has_v = k
        label = 'clean' if not (has_c or has_v) else (
            'both' if has_c and has_v else
            'cancelled-only' if has_c else 'valid-only'
        )
        print(f'  {label:<15} ({has_c=}, {has_v=}) : {len(v)} images')

    splits = split_stratified(stems_by_stratum, (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST))
    for split, stems in splits.items():
        print(f'  {split}: {len(stems)} images')

    if YOLO_ROOT.exists():
        shutil.rmtree(YOLO_ROOT)
    for split in ('train', 'val', 'test'):
        (YOLO_ROOT / 'images' / split).mkdir(parents=True, exist_ok=True)
        (YOLO_ROOT / 'labels' / split).mkdir(parents=True, exist_ok=True)

    for split, stems in splits.items():
        for stem in stems:
            src_img = IMAGES_DIR / f'{stem}.jpg'
            dst_img = YOLO_ROOT / 'images' / split / f'{stem}.jpg'
            dst_lab = YOLO_ROOT / 'labels' / split / f'{stem}.txt'
            shutil.copy2(src_img, dst_img)
            dst_lab.write_text(remapped[stem])

    yaml_text = (
        '# YOLO dataset config - Tier 1 baseline (3-class consolidation)\n'
        f'path: {YOLO_ROOT}\n'
        'train: images/train\n'
        'val:   images/val\n'
        'test:  images/test\n'
        '\n'
        f'nc: {len(NEW_CLASSES)}\n'
        f'names: {NEW_CLASSES}\n'
    )
    (YOLO_ROOT / 'data.yaml').write_text(yaml_text)

    (YOLO_ROOT / 'split.json').write_text(json.dumps({
        'seed': SEED,
        'class_remap': {str(k): v for k, v in OLD_TO_NEW.items()},
        'new_classes': NEW_CLASSES,
        'splits': splits,
    }, indent=2))

    print('\nFinal counts in YOLO dir:')
    for split in ('train', 'val', 'test'):
        n_img = len(list((YOLO_ROOT / 'images' / split).glob('*.jpg')))
        n_lab = len(list((YOLO_ROOT / 'labels' / split).glob('*.txt')))
        n_can = n_val_ans = 0
        for lab in (YOLO_ROOT / 'labels' / split).glob('*.txt'):
            for line in lab.read_text().splitlines():
                if line.startswith('0 '):
                    n_can += 1
                elif line.startswith('1 '):
                    n_val_ans += 1
        print(f'  {split:<5} {n_img} images / {n_lab} labels / '
              f'cancelled={n_can}, valid_answer={n_val_ans}')

    print(f'\nWrote: {YOLO_ROOT}/data.yaml')
    print(f'Audit: {YOLO_ROOT}/split.json')


if __name__ == '__main__':
    main()
