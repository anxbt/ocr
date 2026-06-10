"""Perceive -> Judge OCR pipeline (non-destructive, two-phase, Sonnet both phases).

Replaces the old detect -> mask -> OCR architecture. Instead of destroying
cancelled regions before reading, we:

  PHASE 1 (PERCEIVE): read the WHOLE page top-to-bottom, transcribe everything
    verbatim (including struck/scribbled content), preserve structure (tables,
    headers, question hierarchy, margins), and tag each segment with any VISUAL
    cancellation cue. No judgment, no invention.

  PHASE 2 (JUDGE): given the image + the perceived segments, classify each
    segment's intent (valid_answer / crossed_out / scribbled_out / abandoned /
    rough_work / overwritten / unclear) and a decision (keep / ignore /
    manual_review), then emit the graded transcription (kept content only).

Why two phases: a single OCR call conflates perception and intent. Separating
them fixes the failure modes found in scratch_dataset_batch_001:
  - 0835: hallucinated answer on abandoned work  -> "abandoned" intent, never invent
  - 0928: implied cancellation with no strike     -> contextual-cancellation reasoning
  - 0152/0509/0521: missing headers/top           -> perceive reads the whole page
  - 0175/Page-7: missing tables                    -> perceive transcribes tables
  - 0480/0505: missing diagrams/number lines       -> perceive describes diagrams

Outputs per page in outputs_perceive_judge/:
  <stem>_perceive.json   raw phase-1 output
  <stem>_judge.json      raw phase-2 output
  <stem>_graded.txt      final keep-only transcription (compares like a cleaned.txt)
  <stem>_report.md       human-readable per-segment intent/decision table

Reads OPENROUTER_API_KEY from .env at project root.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
DATASET_ROOT = PROJECT_ROOT / 'scratch_dataset_batch_001_improved'
OUT_DIR = Path(os.environ.get('OUT_DIR', str(PROJECT_ROOT / 'outputs_perceive_judge')))
ENV_FILE = PROJECT_ROOT / '.env'

API_URL = 'https://openrouter.ai/api/v1/chat/completions'
PERCEIVE_MODEL = os.environ.get('PERCEIVE_MODEL', 'anthropic/claude-sonnet-4.6')
JUDGE_MODEL = os.environ.get('JUDGE_MODEL', 'anthropic/claude-sonnet-4.6')
TIMEOUT = 180

# The pages flagged by manual review (label -> full-page image, relative to DATASET_ROOT)
HARD_CASES = {
    '0152': 'images/full_pages/page_7_3bf507a402b7.jpg',   # missing header / Q29
    '0175': 'images/full_pages/page-5_b7345e0c3e7e.jpg',   # missing top + table
    '0480': 'images/full_pages/page_3_8f178d23f1f2.jpg',   # concave-mirror diagram missed
    '0505': 'images/full_pages/page_9_7a4ca08314d6.jpg',   # number line missed
    '0509': 'images/full_pages/page_3_091f6469b771.jpg',   # missing top third
    '0521': 'images/full_pages/page_3_3e38c4113da1.jpg',   # missing Q9 header
    '0835': 'images/full_pages/page_7_64d433a88e5f.jpg',   # hallucinated answer on abandoned work
    '0928': 'images/full_pages/page-1_72be3fde3316.jpg',   # implied cancellation, no strike
}


PERCEIVE_PROMPT = """You are transcribing a scanned page of a student's handwritten exam answer sheet. Your job is PERCEPTION ONLY: capture exactly what is on the page. Do NOT judge what should be graded. Do NOT solve, compute, complete, or infer anything the student did not actually write.

Read the ENTIRE page from top to bottom, including:
- the header / title / date / question numbers at the very top
- the main body
- anything in the margins or side columns (e.g. a rough-work column)
- the very bottom of the page

Return ONLY valid JSON in this exact schema (no markdown fences, no prose):
{
  "segments": [
    {
      "id": 1,
      "region": "header | body | margin | top | bottom",
      "kind": "text | math | table | diagram | question_marker | mcq_option",
      "content": "<verbatim transcription>",
      "visual_cancel_cue": "none | strikethrough | scribble | big_x | boxed",
      "spatial_note": "<optional, e.g. 'flows into the struck block below'>"
    }
  ]
}

Rules:
- Transcribe EVERYTHING verbatim, INCLUDING struck-out, scribbled, or crossed content. A later step decides what to keep; your job is to capture it all.
- NEVER compute or complete an answer. If the work trails off, is incomplete, or is scribbled out, transcribe exactly what is visible and stop. Do not write a final answer the student did not write.
- Tables: transcribe as a Markdown table inside "content", with kind="table". Preserve every row and column.
- Diagrams / figures / number lines / geometry constructions: kind="diagram", content="[diagram: <detailed description sufficient for a grader>]".
- Question numbers / markers (e.g. "Q29", "17 bit 1", "(iii)", "A4."): kind="question_marker". Keep the full marker text so the question hierarchy is preserved.
- Math: plain-text notation, e.g. "x = (-b +/- sqrt(D)) / 2a", "1/f = 1/u + 1/v".
- visual_cancel_cue: report ONLY what you visually SEE (a line through it? a big X over it? dense scribbles? a box around it?). Do NOT infer intent here.
- Output ONLY the JSON object."""


JUDGE_PROMPT_PREFIX = """You are deciding what a teacher should grade on this student's exam page. You are given (1) the page image and (2) a faithful transcription of every segment with any visual cancellation cue that was observed.

For EACH segment, classify the student's INTENT and a grading DECISION. Then produce the final transcription a teacher should grade.

Return ONLY valid JSON (no markdown fences, no prose):
{
  "segments": [
    {"id": 1, "intent": "valid_answer|crossed_out|scribbled_out|abandoned|rough_work|overwritten|unclear", "decision": "keep|ignore|manual_review", "reason": "<short>"}
  ],
  "student_reached_final_answer": true,
  "graded_transcription": "<ONLY the kept content, in natural reading order>",
  "notes": "<short overall note>"
}

Definitions and rules:
- valid_answer -> keep. The student's intended final answer.
- crossed_out / scribbled_out -> ignore. Physically struck through or scribbled over to retract.
- abandoned -> ignore. The work degrades, trails off, or is scribbled WITHOUT reaching a clean final answer; the student gave up. CRITICAL: never treat abandoned/partial work as a final answer, and NEVER fabricate or compute an answer the student did not actually write.
- rough_work -> ignore. Scratch calculations, usually in a margin or side column.
- overwritten -> manual_review. New content written on top of old.
- unclear -> manual_review. Genuinely ambiguous.
- CONTEXTUAL CANCELLATION: if a segment has no physical strike but flows directly into a struck-out or big-X'd block that the student clearly abandoned, treat that segment as part of the cancelled attempt (intent propagates across the whole attempt).
- "graded_transcription" must contain ONLY segments you marked keep, in natural reading order. If student_reached_final_answer is false, do NOT invent one.
- Output ONLY the JSON object.

Here is the perceived transcription to judge:
"""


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


def call_model(model: str, prompt: str, img_b64: str, api_key: str,
               max_retries: int = 3) -> str:
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}
    payload = {
        'model': model,
        'temperature': 0.0,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': prompt},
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
    raise RuntimeError(f'{model} call failed after {max_retries} attempts')


def parse_json(txt: str) -> dict:
    txt = txt.strip()
    if txt.startswith('```'):
        first_nl = txt.find('\n')
        last_fence = txt.rfind('```')
        if first_nl != -1 and last_fence > first_nl:
            txt = txt[first_nl + 1:last_fence].strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        start, end = txt.find('{'), txt.rfind('}')
        if start != -1 and end > start:
            return json.loads(txt[start:end + 1])
        raise


def write_report(label: str, perceive: dict, judge: dict, out_path: Path) -> None:
    seg_by_id = {s.get('id'): s for s in perceive.get('segments', [])}
    lines = [
        f'# Perceive -> Judge report: {label}',
        '',
        f'**Student reached final answer:** {judge.get("student_reached_final_answer")}',
        f'**Notes:** {judge.get("notes", "")}',
        '',
        '| id | kind | region | cue | intent | decision | content (preview) |',
        '|---|---|---|---|---|---|---|',
    ]
    for js in judge.get('segments', []):
        sid = js.get('id')
        ps = seg_by_id.get(sid, {})
        content = (ps.get('content', '') or '').replace('\n', ' / ').replace('|', '\\|')[:60]
        lines.append(
            f'| {sid} | {ps.get("kind","")} | {ps.get("region","")} | '
            f'{ps.get("visual_cancel_cue","")} | {js.get("intent","")} | '
            f'{js.get("decision","")} | {content} |'
        )
    lines += ['', '## Graded transcription (kept only)', '', '```',
              judge.get('graded_transcription', ''), '```']
    out_path.write_text('\n'.join(lines) + '\n')


def process_page(label: str, img_path: Path, api_key: str) -> dict:
    img_b64 = encode_image(img_path)

    t0 = time.time()
    perceive_raw = call_model(PERCEIVE_MODEL, PERCEIVE_PROMPT, img_b64, api_key)
    perceive = parse_json(perceive_raw)
    t_perceive = time.time() - t0
    (OUT_DIR / f'{label}_perceive.json').write_text(json.dumps(perceive, indent=2))

    judge_prompt = JUDGE_PROMPT_PREFIX + json.dumps(perceive, indent=2)
    t0 = time.time()
    judge_raw = call_model(JUDGE_MODEL, judge_prompt, img_b64, api_key)
    judge = parse_json(judge_raw)
    t_judge = time.time() - t0
    (OUT_DIR / f'{label}_judge.json').write_text(json.dumps(judge, indent=2))

    (OUT_DIR / f'{label}_graded.txt').write_text(judge.get('graded_transcription', ''))
    write_report(label, perceive, judge, OUT_DIR / f'{label}_report.md')

    n_seg = len(perceive.get('segments', []))
    n_keep = sum(1 for s in judge.get('segments', []) if s.get('decision') == 'keep')
    reached = judge.get('student_reached_final_answer')
    print(f'  {label}: {n_seg} segments, {n_keep} kept, reached_answer={reached}  '
          f'(perceive {t_perceive:.0f}s + judge {t_judge:.0f}s)', flush=True)
    return {'label': label, 'segments': n_seg, 'kept': n_keep, 'reached': reached}


def main():
    import glob as _glob
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--only', nargs='+', default=None,
                   help='Process only these hard-case labels (e.g. 0835 0928)')
    p.add_argument('--image', type=Path, default=None,
                   help='Process a single arbitrary image (label taken from filename stem)')
    p.add_argument('--dir', type=Path, default=None,
                   help='Process every jpg/png in this folder')
    p.add_argument('--limit', type=int, default=None, help='max images from --dir')
    p.add_argument('--workers', type=int, default=6, help='concurrent pages for --dir')
    args = p.parse_args()

    load_env(ENV_FILE)
    api_key = os.environ.get('OPENROUTER_API_KEY')
    if not api_key:
        sys.exit('ERROR: OPENROUTER_API_KEY not set in .env')

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.dir is not None:
        paths = sorted(q for e in ('*.jpg', '*.jpeg', '*.png')
                       for q in _glob.glob(str(args.dir / e)))
        if args.limit:
            paths = paths[:args.limit]
        jobs = [(Path(q).stem, Path(q)) for q in paths]
    elif args.image is not None:
        jobs = [(args.image.stem, args.image)]
    else:
        labels = args.only or list(HARD_CASES.keys())
        jobs = [(lbl, DATASET_ROOT / HARD_CASES[lbl]) for lbl in labels if lbl in HARD_CASES]

    print(f'Perceive model: {PERCEIVE_MODEL}')
    print(f'Judge model:    {JUDGE_MODEL}')
    print(f'Processing {len(jobs)} page(s) -> {OUT_DIR}\n')

    results = []
    jobs = [(lbl, ip) for lbl, ip in jobs if ip.exists()]
    if args.dir is not None and args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_page, lbl, ip, api_key): lbl for lbl, ip in jobs}
            for f in as_completed(futs):
                try:
                    results.append(f.result())
                except Exception as e:
                    print(f'  {futs[f]}: ERROR {type(e).__name__}: {e}', flush=True)
    else:
        for label, img_path in jobs:
            try:
                results.append(process_page(label, img_path, api_key))
            except Exception as e:
                print(f'  {label}: ERROR {type(e).__name__}: {e}', flush=True)

    n_reached = sum(1 for r in results if r.get('reached'))
    print(f'\nDone. {len(results)} pages processed. reached_final_answer: {n_reached}/{len(results)}')
    print(f'Reports: {OUT_DIR}/<label>_report.md')


if __name__ == '__main__':
    main()
