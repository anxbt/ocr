from sentence_transformers import SentenceTransformer, util
import pdfplumber

_model = None


def _get_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(model_name)
    return _model


def extract_answer_key(pdf_path: str) -> list[str]:
    """Extract answer text blocks from a teacher's answer key PDF."""
    answers = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            answers.extend([line.strip() for line in text.splitlines() if line.strip()])
    return answers


def score_answer(student_answer: str, reference_answers: list[str]) -> dict:
    """Return best cosine similarity score and matched reference text."""
    model = _get_model()
    student_emb = model.encode(student_answer, convert_to_tensor=True)
    ref_embs = model.encode(reference_answers, convert_to_tensor=True)
    scores = util.cos_sim(student_emb, ref_embs)[0]
    best_idx = int(scores.argmax())
    return {
        "score": float(scores[best_idx]),
        "matched_reference": reference_answers[best_idx],
    }
