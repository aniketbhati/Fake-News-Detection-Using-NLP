"""
Flask web dashboard for real-time fake news detection.

Loads the trained TF-IDF + TensorFlow model and serves a simple UI where a
user can paste an article/headline and get an instant Real/Fake prediction
with a confidence score.

Usage:
    python app.py
Then open http://127.0.0.1:5000
"""
import json
import os
import pickle

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request

from preprocessing import clean_text

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "tfidf_nn_model.keras")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

app = Flask(__name__)

model = None
vectorizer = None
metrics = {"accuracy": None, "f1_score": None}


def load_artifacts():
    global model, vectorizer, metrics
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "Model artifacts not found. Train the model first:\n"
            "    python train_tfidf_model.py"
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)


@app.route("/")
def index():
    return render_template("index.html", metrics=metrics)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Please provide article text."}), 400

    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned]).toarray().astype("float32")
    prob_fake = float(model.predict(vec, verbose=0).ravel()[0])

    label = "FAKE" if prob_fake >= 0.5 else "REAL"
    confidence = prob_fake if label == "FAKE" else 1 - prob_fake

    return jsonify({
        "label": label,
        "confidence": round(confidence * 100, 2),
        "prob_fake": round(prob_fake * 100, 2),
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


if __name__ == "__main__":
    load_artifacts()
    app.run(debug=True, host="0.0.0.0", port=5000)
