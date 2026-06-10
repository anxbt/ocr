"""Smoke test: can an off-the-shelf small VLM produce semantically-correct
cancellation boxes on our manually-labeled val pages?

Benchmarks a VLM (default Qwen2.5-VL-7B via OpenRouter) against the golden
manual annotations in data/yolo_manual, on a fixed sample of VAL pages
(never the frozen test set). Reports, per class:

  - recall@IoU0.3 / precision@IoU0.3 (class-aware, greedy matching)
  - mean GT-area coverage by the union of predicted mask boxes
    (the "extent" metric - did the model box the WHOLE cancelled block?)
  - valid_answer area wrongly covered by predicted mask boxes
    (the safety metric - are we hiding real answers?)
  - class-agnostic mask-level recall (mask-class confusion forgiven)

Usage:
  python scripts/smoke_test_vlm.py                 # 7B default
  python scripts/smoke_test_vlm.py --model qwen/qwen-2.5-vl-72b-instruct
  python scripts/smoke_test_vlm.py --limit 5       # quick partial run

Reads OPENROUTER_API_KEY from .env at project root. Idempotent: cached raw
responses in the output dir are reused, so re-runs only call the API for
missing pages.
"""
import argparse
import base64
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
DATA_DIR     = PROJECT_ROOT / 'data' / 'yolo_manual'
SPLIT_FILE   = DATA_DIR / 'split.json'
ENV_FILE     = PROJECT_ROOT / '.env'
OUT_ROOT     = PROJECT_ROOT / 'outputs_smoke_vlm'

CLASSES      = ['crossed_out', 'scribbled_out', 'large_cut',
                'overwritten', 'unclear', 'valid_answer']
MASK_CLASSES = {'crossed_out', 'scribbled_out', 'large_cut'}

API_URL    = 'https://openrouter.ai/api/v1/chat/completions'
TIMEOUT    = 180
SLEEP_SEC  = 0.5
MAX_DIM    = 1280   # resize longest image side to this before sending
RASTER_DIV = 4      # rasterize boxes at 1/4 resolution for area metrics
SEED       = 42
N_LARGECUT = 12     # val pages containing >=1 large_cut box
N_OTHER    = 8      # other val pages

PROMPT = """You are analyzing a handwritten exam page to find regions that must be hidden from grading because the student cancelled them, plus regions that are the student's final answers.

Return ONLY valid JSON in this exact schema (no markdown, no commentary):
{
  "regions": [
    {"class": "<label>", "bbox": [x1, y1, x2, y2]}
  ]
}

CLASSES (use ONLY these six strings):
- "crossed_out":   Text with a line struck through it. Usually one stroke
                   across one line or one value.
- "scribbled_out": Text obscured by many overlapping strokes, scratched
                   until illegible.
- "large_cut":     A LARGE region (a multi-line answer, a paragraph, a whole
                   question attempt, or a rough-work column) cancelled with
                   one or two long diagonal lines or a big X. IMPORTANT: the
                   student intends to cancel the ENTIRE block the line passes
                   over, not just the pixels under the line. Your bbox must
                   cover the WHOLE cancelled block of writing, even the parts
                   the diagonal stroke does not touch.
- "overwritten":   New writing directly ON TOP of older writing, original
                   hard to read.
- "unclear":       You cannot confidently decide cancelled vs valid. Prefer
                   this over guessing.
- "valid_answer":  The student's final intended answer (often underlined,
                   boxed, circled, or marked "Ans:"). Include the full value
                   with units.

DO NOT label (these are NOT cancellation):
- Math notation: arrows, fraction bars, equals signs, ratios
- Geometry construction marks, diagrams, angle arcs
- Ruled/grid lines, margins, page edges, logos, school headers
- Underlines marking a final answer
- A single small correction stroke on one digit/letter

bbox = [x1, y1, x2, y2] in ABSOLUTE pixel coordinates of this image
(top-left origin). If nothing is present return {"regions": []}.
Output ONLY the JSON object."""


# ---------- env / io ----------

def load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        os.environ.setdefault(k.strip(), v.strip())


def pick_sample(split: dict) -> list:
    """Deterministic val-page sample: large_cut pages first, then others."""
    rng = random.Random(SEED)
    val = split['files']['val']
    with_lc, without_lc = [], []
    for stem in val:
        lf = DATA_DIR / 'labels' / 'val' / f'{stem}.txt'
        if not lf.exists():
            continue
        cls = [int(l.split()[0]) for l in lf.read_text().splitlines() if l.strip()]
        (with_lc if 2 in cls else without_lc).append(stem)
    rng.shuffle(with_lc)
    rng.shuffle(without_lc)
    return sorted(with_lc[:N_LARGECUT] + without_lc[:N_OTHER])


def load_gt(stem: str, w: int, h: int) -> list:
    """GT boxes in resized-pixel space: [(class_name, x1, y1, x2, y2)]."""
    out = []
    lf = DATA_DIR / 'labels' / 'val' / f'{stem}.txt'
    for line in lf.read_text().splitlines():
        if not line.strip():
            continue
        c, cx, cy, bw, bh = line.split()
        c = int(c)
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append((CLASSES[c], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return out


def prep_image(stem: str) -> tuple:
    """Load, downscale to MAX_DIM, return (b64_jpeg, w, h)."""
    im = Image.open(DATA_DIR / 'images' / 'val' / f'{stem}.jpg').convert('RGB')
    scale = MAX_DIM / max(im.size)
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)),
                       Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=88)
    return base64.b64encode(buf.getvalue()).decode('utf-8'), im.width, im.height


# ---------- API ----------

def call_vlm(model: str, img_b64: str, api_key: str, max_retries: int = 3) -> dict:
    headers = {'Authorization': f'Bearer {api_key}',
               'Content-Type': 'application/json'}
    payload = {
        'model': model,
        'temperature': 0.0,
        'max_tokens': 2000,   # guard against degenerate repetition loops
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
    raise RuntimeError(f'OpenRouter call failed after {max_retries} attempts')


def parse_regions(resp: dict, w: int, h: int) -> list:
    """-> [(class_name, x1, y1, x2, y2)] clipped to image, junk dropped."""
    txt = resp['choices'][0]['message']['content'].strip()
    if txt.startswith('```'):
        first_nl = txt.find('\n')
        last = txt.rfind('```')
        if first_nl != -1 and last > first_nl:
            txt = txt[first_nl + 1:last].strip()
    try:
        data = json.loads(txt)
    except json.JSONDecodeError:
        s, e = txt.find('{'), txt.rfind('}')
        try:
            data = json.loads(txt[s:e + 1]) if s != -1 and e > s else None
        except json.JSONDecodeError:
            data = None
        if data is None:
            # salvage complete region objects from truncated output
            import re
            pat = re.compile(
                r'\{\s*"class"\s*:\s*"([^"]+)"\s*,\s*"bbox"\s*:\s*'
                r'\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]\s*\}')
            data = {'regions': [
                {'class': m.group(1),
                 'bbox': [float(m.group(i)) for i in range(2, 6)]}
                for m in pat.finditer(txt)]}
    out = []
    for r in data.get('regions', []):
        cls = r.get('class')
        bb = r.get('bbox')
        if cls not in CLASSES or not isinstance(bb, list) or len(bb) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in bb]
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))
        y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append((cls, x1, y1, x2, y2))
    return out


# ---------- metrics ----------

def iou(a, b) -> float:
    ix = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0, min(a[4], b[4]) - max(a[2], b[2]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area_a = (a[3] - a[1]) * (a[4] - a[2])
    area_b = (b[3] - b[1]) * (b[4] - b[2])
    return inter / (area_a + area_b - inter)


def union_mask(boxes, w, h) -> np.ndarray:
    m = np.zeros((h // RASTER_DIV + 1, w // RASTER_DIV + 1), dtype=bool)
    for _, x1, y1, x2, y2 in boxes:
        m[int(y1) // RASTER_DIV:int(y2) // RASTER_DIV + 1,
          int(x1) // RASTER_DIV:int(x2) // RASTER_DIV + 1] = True
    return m


def box_coverage(gt_box, pred_mask) -> float:
    _, x1, y1, x2, y2 = gt_box
    sub = pred_mask[int(y1) // RASTER_DIV:int(y2) // RASTER_DIV + 1,
                    int(x1) // RASTER_DIV:int(x2) // RASTER_DIV + 1]
    return float(sub.mean()) if sub.size else 0.0


def greedy_match(preds, gts, thr=0.3) -> int:
    """Count GT boxes matched by same-class preds at IoU>=thr."""
    used = set()
    matched = 0
    for g in gts:
        best, best_j = 0.0, -1
        for j, p in enumerate(preds):
            if j in used or p[0] != g[0]:
                continue
            v = iou(p, g)
            if v > best:
                best, best_j = v, j
        if best >= thr:
            matched += 1
            used.add(best_j)
    return matched


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='qwen/qwen3-vl-8b-instruct')
    ap.add_argument('--limit', type=int, default=None,
                    help='only run the first N sample pages')
    args = ap.parse_args()

    load_env(ENV_FILE)
    api_key = os.environ.get('OPENROUTER_API_KEY')
    if not api_key:
        sys.exit('OPENROUTER_API_KEY not set (expected in .env)')

    model_dir = OUT_ROOT / args.model.split('/')[-1]
    raw_dir = model_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(SPLIT_FILE.read_text())
    sample = pick_sample(split)
    if args.limit:
        sample = sample[:args.limit]
    print(f'model={args.model}  pages={len(sample)}')

    # ---- inference (cached) ----
    total_in_tok = total_out_tok = 0
    page_results = []
    for i, stem in enumerate(sample, 1):
        img_b64, w, h = prep_image(stem)
        cache = raw_dir / f'{stem}.json'
        if cache.exists():
            resp = json.loads(cache.read_text())
            print(f'[{i}/{len(sample)}] {stem}  (cached)')
        else:
            print(f'[{i}/{len(sample)}] {stem}  calling...', flush=True)
            resp = call_vlm(args.model, img_b64, api_key)
            cache.write_text(json.dumps(resp, indent=1))
            time.sleep(SLEEP_SEC)
        usage = resp.get('usage', {})
        total_in_tok += usage.get('prompt_tokens', 0)
        total_out_tok += usage.get('completion_tokens', 0)
        preds = parse_regions(resp, w, h)
        gts = load_gt(stem, w, h)
        page_results.append((stem, w, h, preds, gts))

    # ---- scoring ----
    per_class = {c: {'gt': 0, 'pred': 0, 'matched': 0, 'coverages': []}
                 for c in CLASSES}
    mask_gt_total = mask_gt_hit = 0          # class-agnostic mask-level
    valid_area_covered = []                   # safety metric
    rows = []
    for stem, w, h, preds, gts in page_results:
        pred_mask_boxes = [p for p in preds if p[0] in MASK_CLASSES]
        pmask = union_mask(pred_mask_boxes, w, h)
        for c in CLASSES:
            cg = [g for g in gts if g[0] == c]
            cp = [p for p in preds if p[0] == c]
            per_class[c]['gt'] += len(cg)
            per_class[c]['pred'] += len(cp)
            per_class[c]['matched'] += greedy_match(cp, cg)
            if c in MASK_CLASSES:
                for g in cg:
                    per_class[c]['coverages'].append(box_coverage(g, pmask))
        # class-agnostic: GT mask box counted hit if covered >=50% by pred mask union
        for g in gts:
            if g[0] in MASK_CLASSES:
                mask_gt_total += 1
                if box_coverage(g, pmask) >= 0.5:
                    mask_gt_hit += 1
        for g in gts:
            if g[0] == 'valid_answer':
                valid_area_covered.append(box_coverage(g, pmask))
        rows.append((stem, len(gts), len(preds)))

    # ---- report ----
    price = {'qwen3-vl-8b-instruct': (0.08, 0.50),
             'qwen3-vl-30b-a3b-instruct': (0.13, 0.52),
             'qwen2.5-vl-72b-instruct': (0.25, 0.75)}  # $/M tok (OpenRouter)
    pin, pout = price.get(args.model.split('/')[-1], (0.0, 0.0))
    cost = total_in_tok / 1e6 * pin + total_out_tok / 1e6 * pout

    lines = [f'# VLM smoke test — {args.model}',
             '',
             f'Pages: {len(sample)} (val split only; seed {SEED}; '
             f'{N_LARGECUT} large_cut pages + {N_OTHER} others)',
             f'Image max dim: {MAX_DIM}px · IoU threshold: 0.3',
             f'Tokens: {total_in_tok:,} in / {total_out_tok:,} out '
             f'≈ ${cost:.3f}',
             '',
             '| class | GT | pred | recall@0.3 | precision@0.3 | mean GT coverage |',
             '|---|---|---|---|---|---|']
    for c in CLASSES:
        d = per_class[c]
        rec = d['matched'] / d['gt'] if d['gt'] else float('nan')
        prec = d['matched'] / d['pred'] if d['pred'] else float('nan')
        cov = (f"{np.mean(d['coverages']):.2f}"
               if d['coverages'] else '—')
        lines.append(f"| {c} | {d['gt']} | {d['pred']} | "
                     f"{rec:.2f} | {prec:.2f} | {cov} |")
    lines += [
        '',
        f'**Class-agnostic mask recall** (GT mask box ≥50% covered by any '
        f'predicted mask box): **{mask_gt_hit}/{mask_gt_total} '
        f'= {mask_gt_hit / mask_gt_total:.2f}**' if mask_gt_total else '',
        f'**Safety — valid_answer area covered by predicted masks:** '
        f'mean {np.mean(valid_area_covered):.3f}, '
        f'max {np.max(valid_area_covered):.3f} '
        f'(n={len(valid_area_covered)})' if valid_area_covered else '',
        '',
        '## Per-page', '',
        '| page | GT boxes | pred boxes |', '|---|---|---|']
    lines += [f'| {s} | {g} | {p} |' for s, g, p in rows]

    report = model_dir / 'report.md'
    report.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nwrote {report}')


if __name__ == '__main__':
    main()
