"""Eval harness: compare two outputs_text/ directories by CER + WER.

The reference directory's *_cleaned.txt files are treated as ground truth.
The candidate directory's *_cleaned.txt files are scored against them.

Usage:
  python tests/eval_harness.py --reference outputs_text_v1_golden \
                               --candidate outputs_text

Per-page TSV is written to <candidate>/eval_report.tsv. Aggregate stats
+ worst-page summary are printed to stdout. rough.txt-flagged hard cases
(kk_004, kk_010) are called out separately.

Sanity-check: running with reference == candidate must return CER = 0 for
every page (identity). Add --self-test to do exactly that.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import jiwer

# Pages explicitly flagged in rough.txt as known-bad cases. The harness
# always prints their per-page numbers so regressions show up visibly.
ROUGH_TXT_CASES = ['kk_004', 'kk_010']

# Per-page CER above this is considered an outlier worth manual review.
HIGH_CER_THRESHOLD = 0.08  # 8%


def score_pair(reference_text: str, candidate_text: str) -> dict:
    """Compute CER + WER between two strings. Returns numeric stats."""
    if not reference_text and not candidate_text:
        cer = 0.0
        wer = 0.0
    elif not reference_text:
        # candidate has content but reference is empty -> all insertions
        cer = float(len(candidate_text))
        wer = float(len(candidate_text.split()))
    else:
        cer = jiwer.cer(reference_text, candidate_text)
        wer = jiwer.wer(reference_text, candidate_text)
    return {
        'cer': cer,
        'wer': wer,
        'len_ref': len(reference_text),
        'len_cand': len(candidate_text),
    }


def collect_pairs(ref_dir: Path, cand_dir: Path) -> list[tuple[str, str, str]]:
    """Return list of (page_id, ref_text, cand_text) for every *_cleaned.txt
    that exists in BOTH dirs.
    """
    pairs = []
    for ref_path in sorted(ref_dir.glob('*_cleaned.txt')):
        stem = ref_path.stem.replace('_cleaned', '')
        cand_path = cand_dir / f'{stem}_cleaned.txt'
        if not cand_path.exists():
            continue
        pairs.append((stem, ref_path.read_text(), cand_path.read_text()))
    return pairs


def run(ref_dir: Path, cand_dir: Path, *, write_tsv: bool = True) -> dict:
    pairs = collect_pairs(ref_dir, cand_dir)
    if not pairs:
        sys.exit(f'No matching *_cleaned.txt pairs found in {ref_dir} vs {cand_dir}')

    rows = []
    for page_id, ref, cand in pairs:
        stats = score_pair(ref, cand)
        rows.append({'page_id': page_id, **stats})

    cers = [r['cer'] for r in rows]
    aggregate = {
        'n_pages':       len(rows),
        'mean_cer':      statistics.mean(cers),
        'median_cer':    statistics.median(cers),
        'p95_cer':       sorted(cers)[int(0.95 * len(cers)) - 1] if len(cers) >= 20 else max(cers),
        'count_above_8pct': sum(1 for c in cers if c > HIGH_CER_THRESHOLD),
        'rows':          rows,
    }

    if write_tsv:
        out_tsv = cand_dir / 'eval_report.tsv'
        with out_tsv.open('w') as f:
            f.write('page_id\tcer\twer\tlen_ref\tlen_cand\thigh_cer\n')
            for r in rows:
                f.write(
                    f"{r['page_id']}\t{r['cer']:.4f}\t{r['wer']:.4f}\t"
                    f"{r['len_ref']}\t{r['len_cand']}\t"
                    f"{'YES' if r['cer'] > HIGH_CER_THRESHOLD else ''}\n"
                )
        aggregate['tsv_path'] = str(out_tsv)

    return aggregate


def print_summary(agg: dict, ref_dir: Path, cand_dir: Path) -> None:
    print(f'Reference: {ref_dir}')
    print(f'Candidate: {cand_dir}')
    print(f'Pages scored: {agg["n_pages"]}')
    print()
    print('Aggregate CER:')
    print(f'  mean   : {agg["mean_cer"]:.4f}  ({agg["mean_cer"]*100:.2f}%)')
    print(f'  median : {agg["median_cer"]:.4f}  ({agg["median_cer"]*100:.2f}%)')
    print(f'  p95    : {agg["p95_cer"]:.4f}  ({agg["p95_cer"]*100:.2f}%)')
    print(f'  pages with CER > {HIGH_CER_THRESHOLD*100:.0f}%: {agg["count_above_8pct"]} / {agg["n_pages"]}')
    print()

    rows_sorted = sorted(agg['rows'], key=lambda r: r['cer'], reverse=True)
    print('Worst 10 pages by CER:')
    print(f'  {"page_id":<12} {"cer":>8} {"wer":>8} {"len_ref":>8} {"len_cand":>8}')
    for r in rows_sorted[:10]:
        print(f'  {r["page_id"]:<12} {r["cer"]:>8.4f} {r["wer"]:>8.4f} '
              f'{r["len_ref"]:>8} {r["len_cand"]:>8}')
    print()

    print('rough.txt-flagged cases:')
    by_id = {r['page_id']: r for r in agg['rows']}
    for page_id in ROUGH_TXT_CASES:
        if page_id in by_id:
            r = by_id[page_id]
            print(f'  {page_id}: cer={r["cer"]:.4f} ({r["cer"]*100:.2f}%)  '
                  f'wer={r["wer"]:.4f}  len_ref={r["len_ref"]}  len_cand={r["len_cand"]}')
        else:
            print(f'  {page_id}: NOT FOUND in candidate')
    print()

    if 'tsv_path' in agg:
        print(f'Per-page TSV: {agg["tsv_path"]}')


def main():
    p = argparse.ArgumentParser(description='Score candidate OCR output vs reference.')
    p.add_argument('--reference', type=Path, required=True,
                   help='Reference directory containing *_cleaned.txt (treated as ground truth)')
    p.add_argument('--candidate', type=Path, required=True,
                   help='Candidate directory containing *_cleaned.txt to be scored')
    p.add_argument('--self-test', action='store_true',
                   help='Verify CER=0 when reference == candidate, then exit')
    p.add_argument('--no-tsv', action='store_true', help='Skip per-page TSV output')
    args = p.parse_args()

    if not args.reference.is_dir():
        sys.exit(f'--reference must be a directory: {args.reference}')
    if not args.candidate.is_dir():
        sys.exit(f'--candidate must be a directory: {args.candidate}')

    if args.self_test:
        agg = run(args.reference, args.reference, write_tsv=False)
        if agg['mean_cer'] != 0.0 or agg['median_cer'] != 0.0:
            sys.exit(f'SELF-TEST FAIL: identity check produced non-zero CER '
                     f'(mean={agg["mean_cer"]}, median={agg["median_cer"]})')
        print(f'SELF-TEST PASS: identity check returns CER=0 across {agg["n_pages"]} pages')
        return

    agg = run(args.reference, args.candidate, write_tsv=not args.no_tsv)
    print_summary(agg, args.reference, args.candidate)


if __name__ == '__main__':
    main()
