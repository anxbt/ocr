"""Convert v2 YOLO labels into the assignment's expected output format.

Reads:
  data/classes_v2.txt           class index -> name
  data/labels_v2/<stem>.txt     YOLO bboxes
  <IMAGES_DIR>/<stem>.jpg|png   original image (needed to denormalise bboxes)

Writes:
  outputs_assignment/<stem>.txt   per-image text in the exact format the
                                  assignment specifies (image_id /
                                  has_cancelled_work / regions / recommendation)
  outputs_assignment/report.json  consolidated machine-readable report for
                                  the whole dataset
  outputs_assignment/summary.txt  top-level counts (how many images had
                                  cancellation, how many regions per label,
                                  etc.) - useful for the assignment writeup

Recommendation mapping (per region label):
  crossed_out    -> ignore_for_grading
  cancelled_work -> ignore_for_grading
  scribbled_out  -> ignore_for_grading
  overwritten    -> manual_review        (ambiguous which version is intended)
  unclear        -> manual_review
  valid_answer   -> keep_as_answer
"""
import json
from pathlib import Path

import cv2

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
IMAGES_DIR   = Path('/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images')
LABELS_DIR   = PROJECT_ROOT / 'data' / 'labels_v2'
CLASSES_FILE = PROJECT_ROOT / 'data' / 'classes_v2.txt'
OUT_DIR      = PROJECT_ROOT / 'outputs_assignment'

CANCELLATION_LABELS = {'crossed_out', 'cancelled_work', 'scribbled_out', 'overwritten'}

RECOMMENDATION = {
    'crossed_out':    'ignore_for_grading',
    'cancelled_work': 'ignore_for_grading',
    'scribbled_out':  'ignore_for_grading',
    'overwritten':    'manual_review',
    'unclear':        'manual_review',
    'valid_answer':   'keep_as_answer',
}


def yolo_to_pixel(line: str, img_w: int, img_h: int):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    class_id = int(parts[0])
    xc, yc, w, h = map(float, parts[1:])
    x1 = max(0, int(round((xc - w / 2) * img_w)))
    y1 = max(0, int(round((yc - h / 2) * img_h)))
    x2 = min(img_w, int(round((xc + w / 2) * img_w)))
    y2 = min(img_h, int(round((yc + h / 2) * img_h)))
    return class_id, [x1, y1, x2, y2]


def format_image(img_path: Path, label_path: Path, classes: list) -> dict:
    """Return a dict shaped like the assignment's expected output."""
    img = cv2.imread(str(img_path))
    if img is None:
        return {
            'image_id': img_path.name,
            'status': 'image_unreadable',
            'has_cancelled_work': False,
            'regions': [],
        }
    h, w = img.shape[:2]

    if not label_path.exists():
        return {
            'image_id': img_path.name,
            'image_size': [w, h],
            'status': 'labeling_failed',
            'has_cancelled_work': None,
            'regions': [],
            'note': 'VLM labeling did not produce a result for this image - manual review required',
        }

    regions = []
    for line in label_path.read_text().splitlines():
        parsed = yolo_to_pixel(line, w, h)
        if parsed is None:
            continue
        class_id, box = parsed
        if class_id >= len(classes):
            continue
        label = classes[class_id]
        regions.append({
            'label': label,
            'box': box,
            'recommendation': RECOMMENDATION.get(label, 'manual_review'),
        })

    has_cancelled = any(r['label'] in CANCELLATION_LABELS for r in regions)

    return {
        'image_id': img_path.name,
        'image_size': [w, h],
        'status': 'labeled',
        'has_cancelled_work': has_cancelled,
        'regions': regions,
    }


def to_assignment_text(record: dict) -> str:
    """Format a record in the exact text shape the assignment specifies."""
    lines = [f"image_id: {record['image_id']}"]
    if record.get('status') == 'labeling_failed':
        lines.append("status: labeling_failed")
        lines.append("has_cancelled_work: unknown")
        lines.append("regions: []")
        lines.append(f"note: {record.get('note', 'labeling failed')}")
        return '\n'.join(lines) + '\n'
    lines.append(f"has_cancelled_work: {str(record['has_cancelled_work']).lower()}")
    lines.append("regions:")
    if not record['regions']:
        lines.append("  []")
    else:
        for r in record['regions']:
            lines.append(f"  - label: {r['label']}")
            lines.append(f"    box: {r['box']}")
            lines.append(f"    recommendation: {r['recommendation']}")
    return '\n'.join(lines) + '\n'


def main():
    if not CLASSES_FILE.exists():
        raise SystemExit(f'Missing {CLASSES_FILE}. Run label_with_qwen_v2.py first.')
    classes = CLASSES_FILE.read_text().strip().splitlines()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(IMAGES_DIR.glob('*.jpg')) + sorted(IMAGES_DIR.glob('*.png'))
    print(f'Formatting {len(image_paths)} images -> {OUT_DIR}')

    all_records = []
    n_labeled = 0
    n_failed = 0
    n_with_cancel = 0
    n_with_valid = 0
    n_with_unclear = 0
    n_clean = 0
    label_totals = {cls: 0 for cls in classes}

    for path in image_paths:
        label_path = LABELS_DIR / f'{path.stem}.txt'
        record = format_image(path, label_path, classes)
        all_records.append(record)

        # per-image text file
        (OUT_DIR / f'{path.stem}.txt').write_text(to_assignment_text(record))

        # counters for summary
        if record.get('status') == 'labeling_failed':
            n_failed += 1
            continue
        n_labeled += 1
        if record['has_cancelled_work']:
            n_with_cancel += 1
        if any(r['label'] == 'valid_answer' for r in record['regions']):
            n_with_valid += 1
        if any(r['label'] == 'unclear' for r in record['regions']):
            n_with_unclear += 1
        if not record['regions']:
            n_clean += 1
        for r in record['regions']:
            if r['label'] in label_totals:
                label_totals[r['label']] += 1

    # Consolidated JSON
    (OUT_DIR / 'report.json').write_text(json.dumps(all_records, indent=2))

    # Summary text
    total = len(all_records)
    summary_lines = [
        '=== Assignment Output Summary ===',
        f'Total images processed:           {total}',
        f'Successfully labeled:             {n_labeled}',
        f'Labeling failed (manual review):  {n_failed}',
        '',
        'Among the successfully labeled:',
        f'  Images with cancelled work:     {n_with_cancel}',
        f'  Images with a valid_answer:     {n_with_valid}',
        f'  Images with unclear regions:    {n_with_unclear}',
        f'  Clean pages (no regions found): {n_clean}',
        '',
        'Region counts by label:',
    ]
    for cls in classes:
        summary_lines.append(f'  {cls:<18} {label_totals[cls]}')
    summary_lines.append('')
    summary_lines.append(f'Per-image text files:  {OUT_DIR}/<image_id>.txt')
    summary_lines.append(f'Consolidated JSON:     {OUT_DIR}/report.json')
    summary = '\n'.join(summary_lines)
    (OUT_DIR / 'summary.txt').write_text(summary + '\n')

    print('\n' + summary)


if __name__ == '__main__':
    main()
