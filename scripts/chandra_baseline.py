"""Run Chandra OCR 2 on outputs_text_v1_golden/*_masked.jpg.

Writes <out_dir>/<stem>_cleaned.txt for every page processed. Used in:
  - Phase B1: off-the-shelf Chandra (--adapter unset)
  - Phase B3: fine-tuned Chandra (--adapter models/chandra_ft100)

The script is idempotent — if a target file already exists it is skipped,
so you can interrupt and resume.

Usage:
    # B1 — off-the-shelf on all 96 pages
    python scripts/chandra_baseline.py

    # B1 quick sanity test on a couple of pages first
    python scripts/chandra_baseline.py --only kk_004 kk_010

    # B3 — fine-tuned Chandra on held-out 10
    python scripts/chandra_baseline.py --adapter models/chandra_ft100 \\
        --out-dir outputs_text_chandra_ft100 --only-file data/yolo/heldout.txt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from chandra.model.hf import generate_hf
from chandra.model.schema import BatchInputItem
from chandra.output import parse_markdown

PROJECT_ROOT = Path('/Users/rishav/Desktop/exam-ocr-pipeline')
GOLDEN_DIR = PROJECT_ROOT / 'outputs_text_v1_golden'
DEFAULT_OUT_DIR = PROJECT_ROOT / 'outputs_text_chandra_baseline'

CHANDRA_MODEL = 'datalab-to/chandra-ocr-2'
PROMPT_TYPE = 'ocr'  # 'ocr' = simple HTML transcription, 'ocr_layout' = with layout blocks


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def load_model(adapter_path: Path | None = None):
    device = pick_device()
    dtype = torch.bfloat16 if device in ('mps', 'cuda') else torch.float32
    print(f'Loading {CHANDRA_MODEL} on {device} ({dtype})...', flush=True)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        CHANDRA_MODEL,
        dtype=dtype,
        device_map=device,
    )
    if adapter_path is not None:
        from peft import PeftModel
        print(f'Attaching LoRA adapter from {adapter_path}', flush=True)
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    model.processor = AutoProcessor.from_pretrained(CHANDRA_MODEL)
    model.processor.tokenizer.padding_side = 'left'
    print(f'Model loaded in {time.time() - t0:.1f}s', flush=True)
    return model


def ocr_page(model, image_path: Path) -> str:
    img = Image.open(image_path).convert('RGB')
    batch = [BatchInputItem(image=img, prompt_type=PROMPT_TYPE)]
    result = generate_hf(batch, model)[0]
    return parse_markdown(result.raw)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--adapter', type=Path, default=None,
                   help='Optional LoRA adapter directory (Phase B3 use)')
    p.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR,
                   help=f'Where to write *_cleaned.txt (default {DEFAULT_OUT_DIR.name})')
    p.add_argument('--only', nargs='+', default=None,
                   help='Process only these page stems (e.g. kk_004 kk_010)')
    p.add_argument('--only-file', type=Path, default=None,
                   help='Text file with one page stem per line (overrides --only)')
    p.add_argument('--input-dir', type=Path, default=GOLDEN_DIR,
                   help=f'Directory to read *_masked.jpg from (default {GOLDEN_DIR.name})')
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    masked_paths = sorted(args.input_dir.glob('*_masked.jpg'))
    if args.only_file is not None:
        wanted = {ln.strip() for ln in args.only_file.read_text().splitlines() if ln.strip()}
        masked_paths = [p for p in masked_paths if p.stem.replace('_masked', '') in wanted]
    elif args.only is not None:
        wanted = set(args.only)
        masked_paths = [p for p in masked_paths if p.stem.replace('_masked', '') in wanted]

    if not masked_paths:
        sys.exit(f'No *_masked.jpg files matched in {args.input_dir}')

    print(f'Will process {len(masked_paths)} pages -> {args.out_dir}', flush=True)

    model = load_model(adapter_path=args.adapter)

    n_ok = n_fail = n_skip = 0
    t_start = time.time()
    for i, mp in enumerate(masked_paths, 1):
        stem = mp.stem.replace('_masked', '')
        out_path = args.out_dir / f'{stem}_cleaned.txt'
        if out_path.exists():
            n_skip += 1
            print(f'[{i:3d}/{len(masked_paths)}] {stem} [SKIP exists]', flush=True)
            continue
        try:
            t0 = time.time()
            text = ocr_page(model, mp)
            dt = time.time() - t0
            out_path.write_text(text)
            n_ok += 1
            preview = text.replace('\n', ' / ')[:60]
            print(f'[{i:3d}/{len(masked_paths)}] {stem}: {len(text)} chars in {dt:.1f}s | {preview}', flush=True)
        except Exception as e:
            print(f'[{i:3d}/{len(masked_paths)}] {stem}: ERROR {type(e).__name__}: {e}', flush=True)
            n_fail += 1

    elapsed = time.time() - t_start
    print(f'\nDone in {elapsed:.0f}s. OK={n_ok}, FAIL={n_fail}, SKIP={n_skip}')
    print(f'Output: {args.out_dir}')


if __name__ == '__main__':
    main()
