from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.features import load_vectorizer

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))

app = FastAPI(
    title="Automated SMS Spam Detection API",
    description="TF-IDF + ML SMS spam classifier with CI/CD quality gates and containerized deployment.",
    version="1.0.0",
)

_vectorizer = None
_classifier = None
_model_name = "unknown"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Incoming SMS message text")


class PredictResponse(BaseModel):
    text: str
    label: str
    is_spam: bool
    spam_probability: Optional[float] = None
    model: str


def _load_artifacts() -> None:
    global _vectorizer, _classifier, _model_name
    if _vectorizer is not None and _classifier is not None:
        return

    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    _vectorizer = load_vectorizer(vectorizer_path)

    summary_path = MODELS_DIR / "training_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        _model_name = os.getenv("MODEL_NAME", summary.get("selected_best_model", "multinomial_nb"))
    else:
        _model_name = os.getenv("MODEL_NAME", "multinomial_nb")

    model_path = MODELS_DIR / f"{_model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model file not found at: {model_path}")
    _classifier = joblib.load(model_path)


@app.on_event("startup")
def on_startup() -> None:
    _load_artifacts()


@app.get("/health")
def health() -> dict[str, str]:
    _load_artifacts()
    return {"status": "ok", "model": _model_name}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    cleaned_input = payload.text.strip()
    if not cleaned_input:
        raise HTTPException(status_code=400, detail="SMS text cannot be empty or whitespace only.")

    _load_artifacts()
    assert _vectorizer is not None
    assert _classifier is not None

    features = _vectorizer.transform([cleaned_input])
    pred = int(_classifier.predict(features)[0])

    spam_prob: Optional[float] = None
    if hasattr(_classifier, "predict_proba"):
        probs = _classifier.predict_proba(features)[0]
        spam_prob = float(probs[1])

    return PredictResponse(
        text=cleaned_input,
        label="spam" if pred == 1 else "ham",
        is_spam=(pred == 1),
        spam_probability=spam_prob,
        model=_model_name,
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SMS Spam Detector</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 640px; margin: 40px auto; padding: 0 16px; background: #f6f8fa; }
    .card { background: #fff; padding: 24px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
    textarea { width: 100%; height: 100px; padding: 10px; font-size: 15px; border-radius: 6px; border: 1px solid #ccc; }
    button { margin-top: 12px; padding: 10px 18px; font-size: 15px; border: none; border-radius: 6px; background: #1f6feb; color: #fff; cursor: pointer; }
    button:hover { background: #1558c0; }
    .result { margin-top: 18px; padding: 14px; border-radius: 8px; background: #eef2f6; display: none; }
    .spam { background: #ffe5e5; color: #991b1b; }
    .ham { background: #dcfce7; color: #166534; }
  </style>
</head>
<body>
  <div class="card">
    <h2>SMS Spam Detection System</h2>
    <p>Enter an SMS message below to classify it as <strong>Spam</strong> or <strong>Ham</strong>.</p>
    <textarea id="smsText" placeholder="e.g., URGENT! You have won a £1,000 prize. Reply WIN to 85233..."></textarea>
    <br />
    <button onclick="checkSpam()">Classify SMS</button>
    <div id="resultBox" class="result"></div>
  </div>
  <script>
    async function checkSpam() {
      const text = document.getElementById("smsText").value;
      const box = document.getElementById("resultBox");
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      const data = await res.json();
      box.style.display = "block";
      if (!res.ok) {
        box.className = "result spam";
        box.innerText = "Error: " + (data.detail || "Invalid request");
        return;
      }
      box.className = "result " + (data.is_spam ? "spam" : "ham");
      const probText = data.spam_probability !== null
        ? ` | Spam probability: ${(data.spam_probability * 100).toFixed(2)}%`
        : "";
      box.innerHTML = `<strong>Prediction: ${data.label.toUpperCase()}</strong>${probText}<br/><small>Model: ${data.model}</small>`;
    }
  </script>
</body>
</html>
"""
