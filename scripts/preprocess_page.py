"""Image preprocessing for handwritten exam pages.

Pipeline (apply in order, each step optional):
  raw image
    -> deskew (correct rotation via projection-profile maximisation)
    -> illumination normalisation (subtract background gradient)
    -> contrast stretch (CLAHE on L-channel)
    -> optional 2x upscale (INTER_CUBIC) if width < min_width

Designed as both a library (import-and-call) and a CLI for batch preview.

Note on coordinates: deskew rotates and upscale resizes. If you preprocess
an image AFTER Qwen has labelled it, the existing bboxes in data/labels_v2/
will no longer line up. For pipeline use, either run preprocessing FIRST
then re-label, or stick to the dimension-preserving steps (illumination +
contrast only).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def deskew(img: np.ndarray, max_angle: float = 8.0, step: float = 0.5) -> np.ndarray:
    """Correct page rotation via projection-profile maximisation.

    Rotates the image by candidate angles within ±max_angle degrees and
    picks the one whose horizontal projection has the highest variance
    (= sharpest text lines). More robust on handwriting than Hough lines.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape

    best_angle = 0.0
    best_score = -1.0
    for angle in np.arange(-max_angle, max_angle + step / 2, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
        rotated = cv2.warpAffine(
            binary, M, (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REPLICATE,
        )
        score = rotated.sum(axis=1).var()
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    if abs(best_angle) < step:
        return img.copy()
    M = cv2.getRotationMatrix2D((w / 2, h / 2), best_angle, 1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def normalize_illumination(img: np.ndarray) -> np.ndarray:
    """Subtract background illumination gradient using morphological closing.

    For phone-scanned pages with shadow gradients. Closing with a kernel
    larger than the biggest character estimates the background; we divide
    the page by the background to flatten illumination.
    """
    h, w = img.shape[:2]
    k = max(51, min(h, w) // 20)
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))

    if len(img.shape) == 3:
        channels = cv2.split(img)
        out = []
        for ch in channels:
            background = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, kernel)
            out.append(cv2.divide(ch, background, scale=255))
        return cv2.merge(out)
    background = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    return cv2.divide(img, background, scale=255)


def enhance_contrast(img: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE to the lightness channel to improve faint handwriting."""
    if len(img.shape) == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)


def maybe_upscale(img: np.ndarray, min_width: int = 1600) -> np.ndarray:
    """Upscale via cubic interpolation if the page is below min_width.

    cv2.dnn_superres would give a sharper result but requires a separate
    model download. INTER_CUBIC is sufficient for going from ~1000 to
    ~1600 px on handwritten pages.
    """
    h, w = img.shape[:2]
    if w >= min_width:
        return img.copy()
    scale = min_width / w
    return cv2.resize(
        img, (min_width, int(h * scale)),
        interpolation=cv2.INTER_CUBIC,
    )


def preprocess(
    img: np.ndarray,
    *,
    do_deskew: bool = True,
    do_illumination: bool = True,
    do_contrast: bool = True,
    do_upscale: bool = True,
    min_width: int = 1600,
) -> np.ndarray:
    """Apply the full pipeline. Each step is independently toggleable."""
    out = img
    if do_deskew:
        out = deskew(out)
    if do_illumination:
        out = normalize_illumination(out)
    if do_contrast:
        out = enhance_contrast(out)
    if do_upscale:
        out = maybe_upscale(out, min_width=min_width)
    return out


def main():
    p = argparse.ArgumentParser(description='Preprocess exam page images.')
    p.add_argument('input', type=Path, help='Input image or directory of images')
    p.add_argument('output', type=Path, help='Output image or directory')
    p.add_argument('--no-deskew', action='store_true')
    p.add_argument('--no-illumination', action='store_true')
    p.add_argument('--no-contrast', action='store_true')
    p.add_argument('--no-upscale', action='store_true')
    p.add_argument('--min-width', type=int, default=1600,
                   help='Upscale below this width (default 1600)')
    args = p.parse_args()

    flags = {
        'do_deskew': not args.no_deskew,
        'do_illumination': not args.no_illumination,
        'do_contrast': not args.no_contrast,
        'do_upscale': not args.no_upscale,
        'min_width': args.min_width,
    }

    if args.input.is_dir():
        args.output.mkdir(parents=True, exist_ok=True)
        paths = sorted(args.input.glob('*.jpg')) + sorted(args.input.glob('*.png'))
        for img_path in paths:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f'SKIP unreadable: {img_path.name}', flush=True)
                continue
            out = preprocess(img, **flags)
            out_path = args.output / img_path.name
            cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f'{img_path.name}: {img.shape[1]}x{img.shape[0]} -> '
                  f'{out.shape[1]}x{out.shape[0]}', flush=True)
    else:
        img = cv2.imread(str(args.input))
        if img is None:
            sys.exit(f'Cannot read: {args.input}')
        out = preprocess(img, **flags)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f'{args.input.name}: {img.shape[1]}x{img.shape[0]} -> '
              f'{out.shape[1]}x{out.shape[0]}')


if __name__ == '__main__':
    main()
