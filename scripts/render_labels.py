"""Render YOLO labels onto the original images so you can spot-check Qwen's work.

Reads:
  data/classes.txt              -> class index -> name
  data/labels/<stem>.txt        -> YOLO bboxes (one row per region)
  <IMAGES_DIR>/<stem>.jpg|png   -> original image

Writes:
  outputs_labels/<stem>_labeled.png  -> original image with coloured bboxes
                                        + class labels + per-image summary text

Colour key:
  scribble     -> red outline
  final_answer -> green outline
"""
from pathlib import Path

import cv2

# ----- Config -----
PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
IMAGES_DIR   = Path('/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images')
LABELS_DIR   = PROJECT_ROOT / 'data' / 'labels'
CLASSES_FILE = PROJECT_ROOT / 'data' / 'classes.txt'
OUTPUTS_DIR  = PROJECT_ROOT / 'outputs_labels'

CLASSES = CLASSES_FILE.read_text().strip().splitlines()

# BGR colour per class (cv2 uses BGR, not RGB)
COLOURS = {
    'scribble':     (0,   0, 255),   # red
    'final_answer': (0, 200,   0),   # green
}
DEFAULT_COLOUR = (255, 255, 255)
BOX_THICKNESS  = 4
FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.8
DISPLAY_W_CAP  = 1200  # downscale wide images so output PNGs are easy to scroll


def yolo_to_pixel(line: str, img_w: int, img_h: int):
    """Parse one YOLO row 'class_id xc yc w h' (all normalised) -> pixel bbox."""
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

    if label_path.exists():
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

            # bbox outline
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, BOX_THICKNESS)

            # filled label background + class name text
            (tw, th), _ = cv2.getTextSize(cls_name, FONT, FONT_SCALE, 2)
            cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 8, y1), colour, -1)
            cv2.putText(img, cls_name, (x1 + 4, y1 - 6),
                        FONT, FONT_SCALE, (255, 255, 255), 2)

    # Summary banner top-left: filename + per-class counts
    summary = f'{img_path.name}  |  ' + '  '.join(
        f'{c}={n}' for c, n in counts.items()
    )
    (bw, bh), _ = cv2.getTextSize(summary, FONT, 0.9, 2)
    cv2.rectangle(img, (0, 0), (bw + 20, bh + 20), (0, 0, 0), -1)
    cv2.putText(img, summary, (10, bh + 8), FONT, 0.9, (255, 255, 255), 2)

    # Cap width for easier scrolling in Preview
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
    total = {cls: 0 for cls in CLASSES}

    for i, path in enumerate(image_paths, 1):
        label_path = LABELS_DIR / f'{path.stem}.txt'
        out_path = OUTPUTS_DIR / f'{path.stem}_labeled.png'
        counts = render(path, label_path, out_path)
        if not counts:
            n_fail += 1
            print(f'[{i:3d}/{len(image_paths)}] {path.name} [FAIL]')
            continue
        for k, v in counts.items():
            total[k] += v
        n_ok += 1
        if i % 10 == 0 or i == len(image_paths):
            print(f'[{i:3d}/{len(image_paths)}] rendered')

    print(f'\nDone. Rendered {n_ok}/{len(image_paths)}, failed {n_fail}.')
    print(f'  Total bboxes drawn: ' + ', '.join(f'{c}={n}' for c, n in total.items()))
    print(f'  Open in Finder: open {OUTPUTS_DIR}')


if __name__ == '__main__':
    main()
