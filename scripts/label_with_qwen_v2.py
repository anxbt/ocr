"""Label exam images with Qwen 2.5-VL 72B using the assignment's 6-label vocabulary.

Differences from v1 (label_with_qwen.py):
- 6 classes instead of 2 (crossed_out, cancelled_work, scribbled_out,
  overwritten, unclear, valid_answer) per the problem statement
- Prompt explicitly handles whole-question cross-outs and exempts math /
  geometry / editing-strokes (fixes V1 issues the user observed)
- Outputs go to data/labels_v2/ and data/raw_vlm_v2/ so v1 stays intact
  for A/B comparison

Reads OPENROUTER_API_KEY from .env at project root.
"""
import base64
import json
import os
import sys
import time
from pathlib import Path

import cv2
import requests

# ----- Config -----
PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
IMAGES_DIR   = Path('/Users/rishav/Desktop/ocr/crossed_out_handwriting_dataset/images')
LABELS_DIR   = PROJECT_ROOT / 'data' / 'labels_v2'
RAW_DIR      = PROJECT_ROOT / 'data' / 'raw_vlm_v2'
CLASSES_FILE = PROJECT_ROOT / 'data' / 'classes_v2.txt'
ENV_FILE     = PROJECT_ROOT / '.env'

# Six labels from the assignment's "Suggested Labels" section
CLASSES = [
    'crossed_out',
    'cancelled_work',
    'scribbled_out',
    'overwritten',
    'unclear',
    'valid_answer',
]

MODEL     = 'qwen/qwen-2.5-vl-72b-instruct'
API_URL   = 'https://openrouter.ai/api/v1/chat/completions'
SLEEP_SEC = 0.5
TIMEOUT   = 120

PROMPT = """You are labeling handwritten exam pages to identify regions that may need to be ignored, masked, or reviewed before OCR and grading.

Return ONLY valid JSON in this exact schema (no markdown, no commentary):
{
  "regions": [
    {"class": "<label>", "bbox": [x1, y1, x2, y2]}
  ]
}

CLASSES (use ONLY these six strings):
- "crossed_out":    Text with a single line struck through it. Usually one
                    stroke across one line of writing.
- "cancelled_work": A LARGER region (often a full answer, paragraph, or whole
                    question) explicitly cancelled, typically with a big X
                    mark or one or two diagonal lines across the whole region.
                    If a student crossed out their entire attempt at a
                    question, the whole question and its working go into
                    ONE cancelled_work box - do NOT also tag a valid_answer
                    inside it.
- "scribbled_out":  Text obscured by multiple overlapping pen strokes,
                    deliberately scratched until illegible.
- "overwritten":    The student wrote new content directly ON TOP of older
                    content, making the original hard to read.
- "unclear":        Ambiguous regions where you cannot confidently decide
                    whether this is cancelled work or a valid answer. Prefer
                    this label over guessing.
- "valid_answer":   The student's final intended answer, typically
                    underlined, boxed, circled, or preceded by markers like
                    "Ans:", "B)", "C)", or an arrow. Capture the FULL value
                    including numbers, units, and symbols (e.g. include the
                    "10" in "h = 10", not just "h =").

DO NOT label (these are NOT cancellation):
- Math notation: => , <- , ->, equals with arrow, fraction strikes, ratios
- Geometry construction marks: angle arcs, perpendicular ticks, tangent marks,
  triangles with intersecting medians/altitudes (these are diagrams, not scribbles)
- Ruled lines, grid paper lines, page margins, page edges
- Institutional logos, school headers, branding
- Underlines that are NOT marking a final answer
- Single editing strokes correcting one digit/letter (e.g. crossing a 6 to
  write 3 beside it - that's a math correction, not a cancellation)

bbox = [x1, y1, x2, y2] in ABSOLUTE pixel coords (top-left to bottom-right).
If a region is hard to classify but clearly NOT a valid answer, use "unclear".
If nothing of interest is present, return {"regions": []}.
Output ONLY the JSON object. No prose, no markdown fences."""


def load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        os.environ.setdefault(k.strip(), v.strip())


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode('utf-8')


def call_qwen(image_path: Path, api_key: str, max_retries: int = 3) -> dict:
    img_b64 = encode_image(image_path)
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
                {'type': 'text', 'text': PROMPT},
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
            return r.json()
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            wait = 2 ** attempt
            print(f'    transient error ({e}), retrying in {wait}s', flush=True)
            time.sleep(wait)
            continue
    raise RuntimeError(f'OpenRouter call failed after {max_retries} attempts')


def parse_response(resp: dict) -> list:
    txt = resp['choices'][0]['message']['content'].strip()
    if txt.startswith('```'):
        first_nl = txt.find('\n')
        last_fence = txt.rfind('```')
        if first_nl != -1 and last_fence > first_nl:
            txt = txt[first_nl + 1:last_fence].strip()
    try:
        data = json.loads(txt)
    except json.JSONDecodeError:
        start = txt.find('{')
        end = txt.rfind('}')
        if start != -1 and end > start:
            data = json.loads(txt[start:end + 1])
        else:
            raise
    return data.get('regions', [])


def to_yolo(regions: list, img_w: int, img_h: int) -> str:
    lines = []
    for r in regions:
        cls = str(r.get('class', '')).strip().lower()
        if cls not in CLASSES:
            continue
        class_id = CLASSES.index(cls)
        bbox = r.get('bbox')
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        x1, x2 = sorted([float(x1), float(x2)])
        y1, y2 = sorted([float(y1), float(y2)])
        xc = (x1 + x2) / 2 / img_w
        yc = (y1 + y2) / 2 / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        xc, yc = max(0.0, min(1.0, xc)), max(0.0, min(1.0, yc))
        bw, bh = max(0.0, min(1.0, bw)), max(0.0, min(1.0, bh))
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f'{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}')
    return '\n'.join(lines)


def main():
    load_env(ENV_FILE)
    api_key = os.environ.get('OPENROUTER_API_KEY')
    if not api_key:
        sys.exit(
            f'ERROR: OPENROUTER_API_KEY not set.\n'
            f'  Either export it in your shell, or add this line to {ENV_FILE}:\n'
            f'    OPENROUTER_API_KEY=sk-or-v1-...'
        )

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLASSES_FILE.write_text('\n'.join(CLASSES))

    image_paths = sorted(IMAGES_DIR.glob('*.jpg')) + sorted(IMAGES_DIR.glob('*.png'))
    if not image_paths:
        sys.exit(f'No images found in {IMAGES_DIR}')

    print(f'Labeling {len(image_paths)} images with {MODEL}')
    print(f'  -> {LABELS_DIR}')
    print(f'  classes: {CLASSES}\n')

    n_ok = n_fail = 0
    class_counts = {cls: 0 for cls in CLASSES}
    t_start = time.time()

    for i, path in enumerate(image_paths, 1):
        label_path = LABELS_DIR / f'{path.stem}.txt'
        if label_path.exists():
            print(f'[{i:3d}/{len(image_paths)}] {path.name} [SKIP already labeled]', flush=True)
            continue
        try:
            img = cv2.imread(str(path))
            if img is None:
                print(f'[{i:3d}/{len(image_paths)}] {path.name} [SKIP unreadable]', flush=True)
                n_fail += 1
                continue
            h, w = img.shape[:2]

            resp = call_qwen(path, api_key)
            # Save raw response BEFORE parsing so we can debug parse failures
            (RAW_DIR / f'{path.stem}.json').write_text(json.dumps(resp, indent=2))

            if 'choices' not in resp:
                (RAW_DIR / f'{path.stem}.error.json').write_text(json.dumps(resp, indent=2))
                err_msg = resp.get('error', {}).get('message', str(resp)[:200])
                print(f'[{i:3d}/{len(image_paths)}] {path.name} -> PROVIDER ERROR: {err_msg}', flush=True)
                n_fail += 1
                time.sleep(SLEEP_SEC)
                continue
            try:
                regions = parse_response(resp)
            except json.JSONDecodeError as e:
                # Model returned unparseable content; the raw is already saved above
                content_preview = resp['choices'][0]['message']['content'][:200]
                print(f'[{i:3d}/{len(image_paths)}] {path.name} -> JSON PARSE FAIL: {e}', flush=True)
                print(f'    content preview: {content_preview!r}', flush=True)
                n_fail += 1
                time.sleep(SLEEP_SEC)
                continue
            yolo_text = to_yolo(regions, w, h)
            label_path.write_text(yolo_text)

            per_image = {cls: 0 for cls in CLASSES}
            for r in regions:
                c = str(r.get('class', '')).lower()
                if c in per_image:
                    per_image[c] += 1
                    class_counts[c] += 1
            n_ok += 1
            summary = ', '.join(f'{k[:6]}={v}' for k, v in per_image.items() if v > 0) or 'clean'
            print(f'[{i:3d}/{len(image_paths)}] {path.name} -> {summary}', flush=True)
        except Exception as e:
            print(f'[{i:3d}/{len(image_paths)}] {path.name} -> ERROR: {e}', flush=True)
            n_fail += 1

        time.sleep(SLEEP_SEC)

    elapsed = time.time() - t_start
    print(f'\nDone in {elapsed:.0f}s.')
    print(f'  Success: {n_ok}/{len(image_paths)},  Failed: {n_fail}')
    print(f'  Class totals:')
    for cls, n in class_counts.items():
        print(f'    {cls:<18} {n}')
    print(f'  YOLO labels in: {LABELS_DIR}')
    print(f'  Raw VLM JSON in: {RAW_DIR}')


if __name__ == '__main__':
    main()
