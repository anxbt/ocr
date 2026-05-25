from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import numpy as np
import cv2

from src.preprocessing.scribble_removal import remove_scribbles
from src.ocr.transcribe import transcribe

app = FastAPI(title="Exam OCR Pipeline API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process")
async def process_sheet(file: UploadFile = File(...)):
    contents = await file.read()
    arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    cleaned = remove_scribbles(image)
    text = transcribe(cleaned)

    return JSONResponse({"transcription": text})
