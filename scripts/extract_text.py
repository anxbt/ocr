"""Extract text from labeled exam pages using Claude Sonnet 4.6 OCR.

Per image, this script produces:
  outputs_text/<stem>_original.txt   OCR of the raw image (baseline)
  outputs_text/<stem>_cleaned.txt    OCR of the image with cancelled regions
                                     painted white (what should be graded)
  outputs_text/<stem>_diff.txt       Human-readable diff showing what was
                                     removed by masking - the "proof" that
                                     detection improves OCR
  outputs_text/<stem>_masked.jpg     The masked image used for cleaned OCR
                                     (visual evidence the masking happened)

Labeling-failed images (kk_035 etc) get a stub _status file instead of OCR.

At the end, summary.txt aggregates per-image character-removal counts so the
assignment writeup can quantify the improvement.

Reads OPENROUTER_API_KEY from .env at project root.
"""
import base64
import difflib
import os
import sys
import time
from pathlib import Path

import cv2
import requests

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
IMAGES_DIR   = Path('/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images')
LABELS_DIR   = PROJECT_ROOT / 'data' / 'labels_v2'
CLASSES_FILE = PROJECT_ROOT / 'data' / 'classes_v2.txt'
OUT_DIR      = PROJECT_ROOT / 'outputs_text'
ENV_FILE     = PROJECT_ROOT / '.env'

MODEL     = 'anthropic/claude-sonnet-4.6'
API_URL   = 'https://openrouter.ai/api/v1/chat/completions'
SLEEP_SEC = 0.3
TIMEOUT   = 120

CANCELLATION_LABELS = {'crossed_out', 'cancelled_work', 'scribbled_out', 'overwritten'}

OCR_PROMPT = """Transcribe the handwritten content visible in this exam page image.

Rules:
- Transcribe ONLY what is clearly written. Skip illegible content.
- Preserve line breaks and the order content appears on the page.
- For math, use plain-text notation (e.g. "x^2", "h = 10", "a/b").
- For diagrams, write "[diagram: brief description]" instead of transcribing.
- For crossed-out or scribbled-out content that you can still partly read,
  transcribe it normally (the cleanup step is handled separately - your job
  is just to read what is on the page).
- Output ONLY the transcription. No headers, no commentary, no markdown."""


def load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        os.environ.setdefault(k.strip(), v.strip())


def yolo_to_pixel(line: str, img_w: int, img_h: int):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    class_id = int(parts[0])
    xc, yc, w, h = map(float, parts[1:])
    x1 = max(0, int((xc - w / 2) * img_w))
    y1 = max(0, int((yc - h / 2) * img_h))
    x2 = min(img_w, int((xc + w / 2) * img_w))
    y2 = min(img_h, int((yc + h / 2) * img_h))
    return class_id, x1, y1, x2, y2


def mask_cancelled(img, label_path: Path, classes: list):
    """Return a copy of img with cancelled regions painted white."""
    masked = img.copy()
    if not label_path.exists():
        return masked
    h, w = img.shape[:2]
    for line in label_path.read_text().splitlines():
        parsed = yolo_to_pixel(line, w, h)
        if parsed is None:
            continue
        class_id, x1, y1, x2, y2 = parsed
        if class_id >= len(classes):
            continue
        if classes[class_id] in CANCELLATION_LABELS:
            masked[y1:y2, x1:x2] = (255, 255, 255)
    return masked


def encode_image_jpeg(img) -> str:
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError('failed to encode image as JPEG')
    return base64.b64encode(buf.tobytes()).decode('utf-8')


def call_sonnet(img, api_key: str, max_retries: int = 3) -> str:
    img_b64 = encode_image_jpeg(img)
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }
    payload = {
        'model': MODEL,
        'temperature': 0.0,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': OCR_PROMPT},
                {'type': 'image_url',
                 'image_url': {'url': f'data:image/jpeg;base64,{img_b64}'}},
            ],
        }],
    }
    for attempt in range(max_retries):
        try:
            r = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT)
            if r.status_code == 429:
                wait = 2 ** attempt * 5
                print(f'    rate-limited, sleeping {wait}s', flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
            if 'choices' not in data:
                raise RuntimeError(f'provider error: {data.get("error", data)}')
            return data['choices'][0]['message']['content'].strip()
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            wait = 2 ** attempt
            print(f'    transient error ({type(e).__name__}), retrying in {wait}s', flush=True)
            time.sleep(wait)
            continue
    raise RuntimeError(f'Sonnet OCR failed after {max_retries} attempts')


def write_diff(original: str, cleaned: str, image_id: str, out_path: Path) -> dict:
    """Write a human-readable diff. Return summary stats."""
    orig_lines  = original.splitlines()
    clean_lines = cleaned.splitlines()
    chars_before = sum(len(l) for l in orig_lines)
    chars_after  = sum(len(l) for l in clean_lines)
    chars_removed = chars_before - chars_after

    diff = list(difflib.unified_diff(
        orig_lines, clean_lines,
        lineterm='',
        fromfile=f'{image_id} BEFORE masking',
        tofile=f'{image_id} AFTER masking',
        n=1,
    ))
    removed_lines = [l[1:] for l in diff
                     if l.startswith('-') and not l.startswith('---')]

    parts = [
        f'=== {image_id} : OCR diff ===',
        f'Characters before masking: {chars_before}',
        f'Characters after masking:  {chars_after}',
        f'Characters removed:        {chars_removed}',
        '',
        'Lines removed by masking (these were inside cancelled regions):',
    ]
    if removed_lines:
        for l in removed_lines:
            parts.append(f'  - {l}')
    else:
        parts.append('  (none - the original OCR already excluded cancelled content)')
    parts.append('')
    parts.append('--- unified diff ---')
    parts.append('\n'.join(diff) if diff else '(identical)')
    out_path.write_text('\n'.join(parts) + '\n')

    return {
        'chars_before':  chars_before,
        'chars_after':   chars_after,
        'chars_removed': chars_removed,
    }


def main():
    load_env(ENV_FILE)
    api_key = os.environ.get('OPENROUTER_API_KEY')
    if not api_key:
        sys.exit('ERROR: OPENROUTER_API_KEY not set in .env')

    if not CLASSES_FILE.exists():
        sys.exit(f'Missing {CLASSES_FILE}. Run label_with_qwen_v2.py first.')
    classes = CLASSES_FILE.read_text().strip().splitlines()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(IMAGES_DIR.glob('*.jpg')) + sorted(IMAGES_DIR.glob('*.png'))
    print(f'Extracting text from {len(image_paths)} images using {MODEL}')
    print(f'  -> {OUT_DIR}\n')

    n_ok = n_skipped = n_fail = 0
    total_removed = 0
    summary_records = []
    t_start = time.time()

    for i, path in enumerate(image_paths, 1):
        label_path = LABELS_DIR / f'{path.stem}.txt'

        # Skip per-image if labeling failed (we don't know which regions to mask)
        if not label_path.exists():
            (OUT_DIR / f'{path.stem}_status_labeling_failed.txt').write_text(
                f'image_id: {path.name}\n'
                f'status: labeling_failed\n'
                f'note: VLM cancellation labeling did not produce a result for this image\n'
                f'      so we cannot perform masked OCR. Manual review required.\n'
            )
            print(f'[{i:3d}/100] {path.name} [SKIP labeling_failed]', flush=True)
            n_skipped += 1
            continue

        # Idempotent: skip if both outputs already exist
        out_orig    = OUT_DIR / f'{path.stem}_original.txt'
        out_cleaned = OUT_DIR / f'{path.stem}_cleaned.txt'
        if out_orig.exists() and out_cleaned.exists():
            print(f'[{i:3d}/100] {path.name} [SKIP already extracted]', flush=True)
            continue

        img = cv2.imread(str(path))
        if img is None:
            print(f'[{i:3d}/100] {path.name} [SKIP unreadable]', flush=True)
            n_fail += 1
            continue

        try:
            # 1) Baseline OCR on raw image
            original_text = call_sonnet(img, api_key)
            out_orig.write_text(original_text)
            time.sleep(SLEEP_SEC)

            # 2) Mask cancelled regions and OCR again
            masked = mask_cancelled(img, label_path, classes)
            cv2.imwrite(str(OUT_DIR / f'{path.stem}_masked.jpg'), masked,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            cleaned_text = call_sonnet(masked, api_key)
            out_cleaned.write_text(cleaned_text)

            # 3) Diff
            stats = write_diff(
                original_text, cleaned_text, path.name,
                OUT_DIR / f'{path.stem}_diff.txt',
            )
            total_removed += stats['chars_removed']
            summary_records.append({'image_id': path.name, **stats})
            n_ok += 1
            print(f"[{i:3d}/100] {path.name} -> "
                  f"{stats['chars_before']} chars -> {stats['chars_after']} "
                  f"({stats['chars_removed']} removed)", flush=True)
        except Exception as e:
            print(f'[{i:3d}/100] {path.name} -> ERROR: {e}', flush=True)
            n_fail += 1

        time.sleep(SLEEP_SEC)

    # Summary
    elapsed = time.time() - t_start
    summary = [
        '=== Text Extraction Summary ===',
        f'Model: {MODEL}',
        f'Wall-clock: {elapsed:.0f}s',
        '',
        f'Successfully processed: {n_ok}/{len(image_paths)}',
        f'Skipped (labeling_failed): {n_skipped}',
        f'Failed: {n_fail}',
        '',
        f'Total characters removed by masking: {total_removed}',
        f'Average per processed image:         {total_removed / max(n_ok, 1):.0f}',
        '',
        'Top 10 images by characters removed (clearest evidence masking helped):',
    ]
    for rec in sorted(summary_records, key=lambda r: r['chars_removed'], reverse=True)[:10]:
        summary.append(
            f"  {rec['image_id']}: {rec['chars_before']} -> {rec['chars_after']} "
            f"({rec['chars_removed']} chars removed)"
        )
    summary_text = '\n'.join(summary)
    (OUT_DIR / 'summary.txt').write_text(summary_text + '\n')
    print('\n' + summary_text)


if __name__ == '__main__':
    main()
