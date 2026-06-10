"""SAM2 pixel-precise mask generation for cancelled regions.

Given a list of bboxes (from Qwen v2 labels), return a per-pixel binary mask
covering just the ink strokes inside those boxes. Replaces the
bbox-rectangle masking that either over-masks (kk_004 padding bleed) or
under-masks (cancelled ink outside the detector's box).

Loads facebook/sam2-hiera-base-plus via transformers (avoids the standalone
sam2 package's CUDA-Triton dependency that breaks Apple Silicon MPS).

Lazy-load: the predictor is materialised on first call; downstream callers
who never invoke pixel_mask_for_bboxes() pay zero startup cost.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

_processor = None
_model = None
_device = None


def _get_predictor():
    """Lazy-load Sam2Processor + Sam2Model. Returns (processor, model, device)."""
    global _processor, _model, _device
    if _processor is not None and _model is not None:
        return _processor, _model, _device

    import torch
    from transformers import Sam2Model, Sam2Processor

    _device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    _processor = Sam2Processor.from_pretrained('facebook/sam2-hiera-base-plus')
    _model = Sam2Model.from_pretrained('facebook/sam2-hiera-base-plus').to(_device)
    _model.eval()
    return _processor, _model, _device


def pixel_mask_for_bboxes(
    img_rgb: np.ndarray,
    bboxes_xyxy: Sequence[Sequence[int]],
) -> np.ndarray:
    """Return a HxW uint8 mask (0 or 255) covering ink within the given bboxes.

    Args:
        img_rgb: HxWx3 RGB image (NOT BGR).
        bboxes_xyxy: iterable of (x1, y1, x2, y2) in pixel coordinates.

    Returns:
        HxW uint8 array. 255 where SAM2 thinks there is ink to mask, 0 elsewhere.
        If bboxes is empty, returns an all-zero mask.
    """
    h, w = img_rgb.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    if not bboxes_xyxy:
        return out

    import torch
    from PIL import Image

    processor, model, device = _get_predictor()
    pil_image = Image.fromarray(img_rgb)

    # SAM2's HuggingFace API accepts a per-image list of boxes
    input_boxes = [[list(map(float, b)) for b in bboxes_xyxy]]
    inputs = processor(
        images=pil_image,
        input_boxes=input_boxes,
        return_tensors='pt',
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs, multimask_output=False)

    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(),
        original_sizes=inputs.get('original_sizes'),
        reshape_input_sizes=inputs.get('reshape_input_sizes'),
    )[0]  # tensor: (n_boxes, 1, H, W) bool

    masks_np = masks.squeeze(1).numpy()  # (n_boxes, H, W) bool
    union = masks_np.any(axis=0)
    out[union] = 255
    return out


def free_model():
    """Release the SAM2 model and processor to free memory."""
    global _processor, _model, _device
    _processor = None
    _model = None
    _device = None
