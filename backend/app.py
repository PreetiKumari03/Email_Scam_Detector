"""
app.py
Flask REST API that serves the trained scam/spam email classifier.

Run:
    python app.py
Then:
    curl http://localhost:5000/health
"""

import json
import os

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

app = Flask(__name__)
CORS(app)  # allow the React dev server (localhost:5173 / 3000) to call this API

vectorizer = joblib.load(os.path.join(MODEL_DIR, "vectorizer.pkl"))
model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))

with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
    METRICS = json.load(f)


def decision_confidence(text_vec):
    """Return a 0-1 'confidence' score regardless of whether the underlying
    model exposes predict_proba (LogisticRegression/NaiveBayes) or only
    decision_function (LinearSVC)."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(text_vec)[0]
        return float(max(proba))
    if hasattr(model, "decision_function"):
        score = model.decision_function(text_vec)[0]
        # squash the raw SVM margin into a 0-1-ish confidence for display
        return float(1 / (1 + pow(2.718281828, -abs(score))))
    return None


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": METRICS.get("selected_model")})


@app.get("/metrics")
def metrics():
    return jsonify(METRICS)


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Field 'text' is required and cannot be empty."}), 400

    text_vec = vectorizer.transform([text])
    pred = int(model.predict(text_vec)[0])
    confidence = decision_confidence(text_vec)

    return jsonify(
        {
            "label": "scam" if pred == 1 else "legitimate",
            "is_scam": bool(pred),
            "confidence": round(confidence, 4) if confidence is not None else None,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
