"""Render the v2 (6-class) YOLO labels onto the original images.

Reads:
  data/classes_v2.txt              -> class index -> name
  data/labels_v2/<stem>.txt        -> YOLO bboxes
  <IMAGES_DIR>/<stem>.jpg|png      -> original image

Writes:
  outputs_labels_v2/<stem>_labeled.png

Colour key (BGR):
  crossed_out     -> bright red
  cancelled_work  -> dark red (more serious cancellation)
  scribbled_out   -> orange
  overwritten     -> purple
  unclear         -> gray
  valid_answer    -> green
"""
from pathlib import Path

import cv2

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
IMAGES_DIR   = Path('/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images')
LABELS_DIR   = PROJECT_ROOT / 'data' / 'labels_v2'
CLASSES_FILE = PROJECT_ROOT / 'data' / 'classes_v2.txt'
OUTPUTS_DIR  = PROJECT_ROOT / 'outputs_labels_v2'

CLASSES = CLASSES_FILE.read_text().strip().splitlines()

# BGR per class
COLOURS = {
    'crossed_out':    (0,   0, 255),   # bright red
    'cancelled_work': (0,  50, 180),   # dark red / maroon
    'scribbled_out':  (0, 140, 255),   # orange
    'overwritten':    (180, 0, 180),   # purple / magenta
    'unclear':        (150, 150, 150), # gray
    'valid_answer':   (0, 200,   0),   # green
}
DEFAULT_COLOUR = (255, 255, 255)
BOX_THICKNESS  = 4
FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.7
DISPLAY_W_CAP  = 1200


def yolo_to_pixel(line: str, img_w: int, img_h: int):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    class_id = int(parts[0])
    xc, yc, w, h = map(float, parts[1:])
    x1 = int((xc - w / 2) * img_w)
    y1 = int((yc - h / 2) * img_h)
    x2 = int((xc + w / 2) * img_w)
    y2 = int((yc + h / 2) * img_h)
    return class_id, x1, y1, x2, y2


def render(img_path: Path, label_path: Path, out_path: Path) -> dict:
    img = cv2.imread(str(img_path))
    if img is None:
        return {}
    h, w = img.shape[:2]

    counts = {cls: 0 for cls in CLASSES}
    labeling_failed = not label_path.exists()

    if not labeling_failed:
        for line in label_path.read_text().splitlines():
            parsed = yolo_to_pixel(line, w, h)
            if parsed is None:
                continue
            class_id, x1, y1, x2, y2 = parsed
            if class_id >= len(CLASSES):
                continue
            cls_name = CLASSES[class_id]
            colour = COLOURS.get(cls_name, DEFAULT_COLOUR)
            counts[cls_name] += 1

            cv2.rectangle(img, (x1, y1), (x2, y2), colour, BOX_THICKNESS)
            (tw, th), _ = cv2.getTextSize(cls_name, FONT, FONT_SCALE, 2)
            cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 8, y1), colour, -1)
            cv2.putText(img, cls_name, (x1 + 4, y1 - 6),
                        FONT, FONT_SCALE, (255, 255, 255), 2)

    # Top banner: filename + per-class counts (or labeling_failed notice)
    if labeling_failed:
        summary = f'{img_path.name}  |  LABELING FAILED - manual review required'
    else:
        nonzero = ' '.join(f'{c}={n}' for c, n in counts.items() if n > 0) or 'clean (no regions)'
        summary = f'{img_path.name}  |  {nonzero}'

    (bw, bh), _ = cv2.getTextSize(summary, FONT, 0.8, 2)
    banner_w = min(bw + 20, img.shape[1])
    cv2.rectangle(img, (0, 0), (banner_w, bh + 20), (0, 0, 0), -1)
    cv2.putText(img, summary, (10, bh + 8), FONT, 0.8, (255, 255, 255), 2)

    if img.shape[1] > DISPLAY_W_CAP:
        scale = DISPLAY_W_CAP / img.shape[1]
        img = cv2.resize(img, (DISPLAY_W_CAP, int(img.shape[0] * scale)))

    cv2.imwrite(str(out_path), img)
    return counts


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(IMAGES_DIR.glob('*.jpg')) + sorted(IMAGES_DIR.glob('*.png'))
    print(f'Rendering {len(image_paths)} images -> {OUTPUTS_DIR}\n')

    n_ok = n_fail = 0
    n_labeling_failed = 0
    total = {cls: 0 for cls in CLASSES}

    for i, path in enumerate(image_paths, 1):
        label_path = LABELS_DIR / f'{path.stem}.txt'
        out_path = OUTPUTS_DIR / f'{path.stem}_labeled.png'
        counts = render(path, label_path, out_path)
        if not counts:
            n_fail += 1
            print(f'[{i:3d}/{len(image_paths)}] {path.name} [FAIL to read image]')
            continue
        if not label_path.exists():
            n_labeling_failed += 1
        for k, v in counts.items():
            total[k] += v
        n_ok += 1
        if i % 10 == 0 or i == len(image_paths):
            print(f'[{i:3d}/{len(image_paths)}] rendered')

    print(f'\nDone. Rendered {n_ok}/{len(image_paths)}.')
    print(f'  Labeling-failed images flagged with red banner: {n_labeling_failed}')
    print(f'  Total bboxes drawn: ' + ', '.join(f'{c}={n}' for c, n in total.items() if n > 0))
    print(f'  Open in Finder: open {OUTPUTS_DIR}')


if __name__ == '__main__':
    main()
