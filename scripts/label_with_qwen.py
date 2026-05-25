"""Label exam images with Qwen 2.5-VL 72B via OpenRouter, output YOLO format.

Reads OPENROUTER_API_KEY from .env at project root.
Outputs:
  data/labels/<image_stem>.txt   YOLO-format bboxes (one row per region)
  data/raw_vlm/<image_stem>.json raw VLM response (for debugging / re-parsing)
  data/classes.txt               class index -> name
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
LABELS_DIR   = PROJECT_ROOT / 'data' / 'labels'
RAW_DIR      = PROJECT_ROOT / 'data' / 'raw_vlm'
CLASSES_FILE = PROJECT_ROOT / 'data' / 'classes.txt'
ENV_FILE     = PROJECT_ROOT / '.env'

CLASSES   = ['scribble', 'final_answer']
MODEL     = 'qwen/qwen-2.5-vl-72b-instruct'
API_URL   = 'https://openrouter.ai/api/v1/chat/completions'
SLEEP_SEC = 0.5         # delay between requests, to be polite to OpenRouter
TIMEOUT   = 120

PROMPT = """You are labeling handwritten exam pages to train a small object detector.

Return ONLY valid JSON in this exact schema (no markdown, no commentary):
{
  "regions": [
    {"class": "scribble",     "bbox": [x1, y1, x2, y2]},
    {"class": "final_answer", "bbox": [x1, y1, x2, y2]}
  ]
}

CLASSES (use ONLY these two strings):
- "scribble":     Regions where the student crossed out, scratched out, or
                  scribbled over their own writing to RETRACT it. Includes
                  big-X cross-outs over a whole answer AND dense multi-stroke
                  scratch-outs. The intent is "ignore this".
- "final_answer": Regions the student marked as their final intended answer,
                  typically underlined, boxed, circled, or preceded by
                  markers like "Ans:", "B)", "C)", or an arrow.

DO NOT box (these are NOT scribbles):
- math notation: => , <- , ->, equal sign with arrow, fraction strikes
- geometry construction marks: angle arcs, perpendicular ticks, tangent marks
- ruled lines, grid paper lines, margins
- institutional logos, headers, school branding
- underlines that are NOT marking a final answer
- single editing strokes correcting one digit/letter (e.g. crossing a 6 to
  write 3 next to it - that's a math correction, not a retraction)

bbox = [x1, y1, x2, y2] in ABSOLUTE pixel coords (top-left to bottom-right).
If nothing of either class is present, return {"regions": []}.
Output ONLY the JSON object. No prose, no markdown fences."""


def load_env(env_path: Path) -> None:
    """Tiny .env reader (avoids python-dotenv dep)."""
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
    """Call OpenRouter with exponential backoff on transient errors."""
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
        # strip markdown fence if model added one despite the instruction
        first_nl = txt.find('\n')
        last_fence = txt.rfind('```')
        if first_nl != -1 and last_fence > first_nl:
            txt = txt[first_nl + 1:last_fence].strip()
    try:
        data = json.loads(txt)
    except json.JSONDecodeError:
        # Try to find the first {...} block and parse that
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
        # clip to [0, 1]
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
    print(f'  -> {LABELS_DIR}\n')

    n_ok = n_fail = n_scribble = n_final = 0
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
            if 'choices' not in resp:
                # Provider returned an error envelope - save raw and skip
                (RAW_DIR / f'{path.stem}.error.json').write_text(json.dumps(resp, indent=2))
                err_msg = resp.get('error', {}).get('message', str(resp)[:200])
                print(f'[{i:3d}/{len(image_paths)}] {path.name} -> PROVIDER ERROR: {err_msg}', flush=True)
                n_fail += 1
                time.sleep(SLEEP_SEC)
                continue
            regions = parse_response(resp)
            yolo_text = to_yolo(regions, w, h)

            (LABELS_DIR / f'{path.stem}.txt').write_text(yolo_text)
            (RAW_DIR / f'{path.stem}.json').write_text(json.dumps(resp, indent=2))

            n_s = sum(1 for r in regions if str(r.get('class', '')).lower() == 'scribble')
            n_f = sum(1 for r in regions if str(r.get('class', '')).lower() == 'final_answer')
            n_scribble += n_s
            n_final    += n_f
            n_ok       += 1
            print(f'[{i:3d}/{len(image_paths)}] {path.name} -> scribble={n_s}, final_answer={n_f}', flush=True)
        except Exception as e:
            print(f'[{i:3d}/{len(image_paths)}] {path.name} -> ERROR: {e}', flush=True)
            n_fail += 1

        time.sleep(SLEEP_SEC)

    elapsed = time.time() - t_start
    print(f'\nDone in {elapsed:.0f}s.')
    print(f'  Success: {n_ok}/{len(image_paths)},  Failed: {n_fail}')
    print(f'  Total scribbles labeled: {n_scribble}')
    print(f'  Total final_answer labeled: {n_final}')
    print(f'  YOLO labels in: {LABELS_DIR}')
    print(f'  Raw VLM JSON in: {RAW_DIR}')


if __name__ == '__main__':
    main()
