import pytesseract
import numpy as np
from PIL import Image


def transcribe(image: np.ndarray, lang: str = "eng") -> str:
    """Run Tesseract OCR on a preprocessed image array."""
    pil_img = Image.fromarray(image)
    config = "--oem 3 --psm 6"  # LSTM engine, assume uniform block of text
    return pytesseract.image_to_string(pil_img, lang=lang, config=config).strip()
