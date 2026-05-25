import cv2
import numpy as np
from PIL import Image


def remove_scribbles(image: np.ndarray) -> np.ndarray:
    """Detect and mask scribbled-out regions using morphological operations."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Scribbles tend to be dense, irregular blobs — dilate to merge strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dense_mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Inpaint over masked regions
    result = cv2.inpaint(image, dense_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return result


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img
